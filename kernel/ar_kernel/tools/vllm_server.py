"""A local `vllm serve` process on a set of GPUs, shared by the captioner and the eval judge."""
from __future__ import annotations

import json
import logging
import math
import secrets
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import psutil
from openai import OpenAI

from .. import telemetry
from ..faults import KernelFault
from ..subproc import file_tail
from .jobs import run_cancellable
from .server import ToolError

log = logging.getLogger(__name__)
RELEASE_SLACK_MIB = 512          # GPU memory counts as released within this of its pre-job level


def local_client(base_url: str, timeout_s: float, api_key: str) -> OpenAI:
    """The OpenAI client for a server on this machine: no proxy lookup, and no connection cap (httpx's default
    is 100): the callers keep as many requests in flight as the server's batch needs."""
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    return OpenAI(base_url=f"{base_url}/v1", api_key=api_key,
                  http_client=httpx.Client(timeout=timeout_s, trust_env=False, limits=limits))


def gpu_memory_mib(gpus: list[int]) -> dict[int, int] | None:
    """memory.used per GPU (nvidia-smi indices, i.e. PCI bus order), or None when it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        used = {int(i): int(m) for i, m in (line.split(",") for line in out.strip().splitlines())}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:    # ValueError: "[N/A]", "[Not Supported]"
        telemetry.error(exc, "no reading")
        return None
    return {g: used[g] for g in gpus if g in used}


FREE_WAITS_S = (4, 8, 16, 32, 64)        # before a job: a job that just ended may still be giving memory back


def gpu_processes(gpus: list[int]) -> set[int] | None:
    """The pids of the compute processes on `gpus`, or None when nvidia-smi cannot list them."""
    def query(what: str) -> list[list[str]]:
        out = subprocess.run(["nvidia-smi", f"--query-{what}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return [[f.strip() for f in line.split(",")] for line in out.strip().splitlines() if line.strip()]
    try:
        index = {uuid: int(i) for i, uuid in query("gpu=index,uuid")}
        return {int(pid) for pid, uuid in query("compute-apps=pid,gpu_uuid") if index.get(uuid) in gpus}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        telemetry.error(exc, "no process list")
        return None


def process_tree(pid: int | None) -> set[int]:
    """`pid` and every process under it (a sandbox: bwrap and what runs inside)."""
    try:
        root = psutil.Process(pid) if pid else None
        return {pid, *(p.pid for p in root.children(recursive=True))} if root else set()
    except psutil.Error:
        return set()


def _names(pids) -> str:
    def name(pid: int) -> str:
        try:
            return f"{pid} ({psutil.Process(pid).name()})"
        except psutil.Error:
            return str(pid)
    return ", ".join(name(p) for p in sorted(pids))


def require_free_gpus(gpus: list[int], limit_mib: int, gpu_memory=gpu_memory_mib, waits=(), sleep=time.sleep,
                      own=set, processes=gpu_processes) -> None:
    """Require free GPUs, retrying waits; raise ToolError for caller-owned occupancy and KernelFault otherwise."""
    with telemetry.span("gpu.free_check", {"gpus": gpus, "limit_mib": limit_mib}) as sp:
        readings = []
        for wait in (*waits, None):
            readings.append(gpu_memory(gpus))
            busy = {g: used for g, used in (readings[-1] or {}).items() if used > limit_mib}
            if not busy or wait is None:
                break
            sleep(wait)
        sp.output = {"readings": readings}
        if not busy:
            telemetry.decision("gpu.blame", {"busy": {}}, ["free", "sandbox", "outside", "unknown"], "free",
                               "every GPU is under the limit")
            return
        usage = ", ".join(f"GPU {g} has {used} MiB in use" for g, used in busy.items())
        pids = processes(list(busy)) or set()
        mine = own()
        outside = pids - mine
        chosen = "outside" if outside else "sandbox" if pids else "unknown"
        telemetry.decision("gpu.blame", {"busy": busy, "pids": sorted(pids), "sandbox": sorted(mine)},
                           ["free", "sandbox", "outside", "unknown"], chosen,
                           {"outside": f"processes outside the sandbox: {_names(outside)}",
                            "sandbox": "only the caller's sandbox holds them",
                            "unknown": "nvidia-smi lists no process on them"}[chosen])
        if outside:
            raise KernelFault(f"the run's GPUs are held by processes outside its sandbox: {usage}; pids {_names(outside)}")
        if pids:
            raise ToolError(f"the GPUs are not free: {usage} (limit {limit_mib} MiB). A kernel GPU job needs them "
                            "empty: stop your own processes that hold GPU memory (`nvidia-smi` lists them), then call again.")
        raise RuntimeError(f"the GPUs are not free and nvidia-smi lists no process on them: {usage} (limit {limit_mib} MiB)")


def wait_gpu_release(gpu_memory, gpus: list[int], before: dict | None,
                     timeout_s: float) -> tuple[dict | None, bool | None]:
    """Wait until every GPU is back within RELEASE_SLACK_MIB of its pre-job memory; returns
    (memory after, released), or (None, None) when GPU memory cannot be read."""
    if before is None:
        return None, None
    deadline = time.monotonic() + timeout_s
    while True:
        after = gpu_memory(gpus)
        if after is None:
            return None, None
        if all(after.get(g, 0) <= used + RELEASE_SLACK_MIB for g, used in before.items()):
            return after, True
        if time.monotonic() > deadline:
            return after, False
        time.sleep(1.0)


def parallelism(gpus: list[int], tensor_parallel: int) -> tuple[int, int]:
    """(tensor-parallel, data-parallel) sizes: dp = len(gpus) // tp."""
    if not 1 <= tensor_parallel <= len(gpus):
        raise ValueError(f"captioner.tensor_parallel {tensor_parallel} does not fit GPUs {gpus}")
    tp, dp = tensor_parallel, len(gpus) // tensor_parallel
    if tp * dp < len(gpus):
        log.warning("vLLM uses %d of the %d passed GPUs (tensor-parallel %d)", tp * dp, len(gpus), tp)
    return tp, dp


def concurrent_requests(c: dict, gpus: list[int]) -> int:
    """Requests a client keeps in flight: every engine's max_num_seqs and 10% more (at most 20), so the
    scheduler always has a request waiting."""
    n = c["max_num_seqs"] * parallelism(gpus, c["tensor_parallel"])[1]
    return n + min(20, math.ceil(n / 10))


def serve_command(c: dict, gpus: list[int], port: int, served_name: str,
                  media_dir: Path | None = None, mm_limits: dict | None = None) -> list[str]:
    """`vllm serve` for the model in config section `c` (the `captioner` block). `mm_limits`: media items
    per prompt (default: one video, no images)."""
    tp, dp = parallelism(gpus, c["tensor_parallel"])
    return ["vllm", "serve", c["model"], "--host", "127.0.0.1", "--port", str(port),
            "--served-model-name", served_name,
            "--tensor-parallel-size", str(tp),
            *(["--data-parallel-size", str(dp)] if dp > 1 else []),
            "--max-model-len", str(c["max_model_len"]),
            "--gpu-memory-utilization", str(c["gpu_memory_utilization"]),
            "--max-num-seqs", str(c["max_num_seqs"]),
            "--max-num-batched-tokens", str(c["max_num_batched_tokens"]),
            "--reasoning-parser", c["reasoning_parser"],
            "--mm-encoder-tp-mode", c["mm_encoder_tp_mode"],
            *(["--speculative-config", json.dumps(c["speculative_config"])] if c.get("speculative_config") else []),
            "--limit-mm-per-prompt", json.dumps(mm_limits or {"image": 0, "video": 1}),
            "--media-io-kwargs", json.dumps(c["media_io_kwargs"]),
            *(["--allowed-local-media-path", str(media_dir)] if media_dir else []),
            *c.get("extra_args", [])]


class VllmServer:
    """Manage an API-key-protected local server in its own process group; return load time after health checks.
    Cancellation returns no load time; stop kills and reaps the group."""

    def __init__(self, env: str, command: list[str], gpus: list[int], port: int, *, cwd: Path,
                 log_path: Path, poll_s: float = 2.0, label: str = "vLLM server") -> None:
        self.env, self.command, self.gpus, self.port = env, command, list(gpus), port
        self.cwd, self.log_path = Path(cwd), Path(log_path)
        self.poll_s, self.label = poll_s, label
        self.api_key = secrets.token_urlsafe(24)
        self._stop, self._cancel, self._exit, self._thread = threading.Event(), None, [], None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _serve(self) -> None:
        try:
            self._exit.append(run_cancellable(
                self.env, self.command, cwd=self.cwd, log_path=self.log_path,
                cancel=SimpleNamespace(is_set=lambda: self._stop.is_set() or bool(self._cancel and self._cancel.is_set())),
                extra_env={"CUDA_VISIBLE_DEVICES": ",".join(map(str, self.gpus)),
                           "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "HF_HUB_OFFLINE": "1",
                           "VLLM_API_KEY": self.api_key}))       # not --api-key: a command line is public
        except Exception as exc:              # noqa: BLE001 -- reported as a startup failure
            telemetry.error(exc, "a startup failure")
            self._exit.append(f"launch failed: {type(exc).__name__}: {exc}")

    def start(self, cancel=None, on_poll=None) -> float | None:
        self._cancel = cancel
        self._thread = telemetry.thread(self._serve, f"ar-vllm-{self.port}")
        started = time.monotonic()
        self._thread.start()
        with httpx.Client(timeout=5, trust_env=False) as http:
            while not (cancel and cancel.is_set()):
                if not self._thread.is_alive():
                    raise RuntimeError(f"the {self.label} exited during startup ({self._exit[0]}):\n"
                                       f"{file_tail(self.log_path, 3000)}")
                try:
                    if http.get(f"{self.base_url}/health").status_code == 200:
                        if on_poll:
                            on_poll()
                        return time.monotonic() - started
                except httpx.HTTPError:
                    pass
                if on_poll:
                    on_poll()
                time.sleep(self.poll_s)
        return None

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        return self._exit[0] if self._exit else None
