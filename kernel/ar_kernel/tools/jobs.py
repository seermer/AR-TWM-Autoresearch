"""Asynchronous GPU jobs. One job at a time, under the run's GPU lock. A finished job's result goes to a
file in the caller's staging directory; the caller is told the path and a summary."""
from __future__ import annotations

import math
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Protocol

from pydantic import Field

from mcp.server.mcpserver import Context

from .. import telemetry
from ..archive.activity import add_activity
from ..faults import KernelFault, disk_fault
from ..subproc import KILL_FORCE_GRACE_SECONDS, KILL_GRACE_SECONDS, run_in_env
from .server import SHOWN, ToolError, ToolHealth, fault_or_count, publish

_DEFAULT_POLL_S = 1.0
REPEAT_WINDOW_S = 600                 # a model-loading tool job sent within this of another gets a note
# Shutdown waits for cancellation polling and both process-group kill grace periods.
_SHUTDOWN_JOIN_S = _DEFAULT_POLL_S + KILL_GRACE_SECONDS + KILL_FORCE_GRACE_SECONDS + 5


class JobBackend(Protocol):
    name: str
    tool: str

    def run(self, job: "Job", cancel: threading.Event, report: Callable[[dict], None]) -> dict: ...


@dataclass
class Job:
    id: str
    backend: str
    args: dict
    node: str
    token: str
    caller: Any = None                # who submitted it: where its result file goes
    phase: str = "-"
    attempt: int = 0
    state: str = "queued"
    progress: dict = field(default_factory=dict)
    result_file: str | None = None    # /workspace/staging/results/<backend>-<id>.json, once finished
    summary: dict | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    span: Any = None                  # job.<tool>, from submit to the final state


_TERMINAL = {"done", "failed", "canceled"}
_STATUS = {"done": "ok", "failed": "error", "canceled": "cancelled"}


def attempt_jobs_dir(run_dir: Path, node: str, phase: str, attempt: int) -> Path:
    """The kernel-private work folders of a phase attempt's jobs."""
    return Path(run_dir) / "jobs" / node / f"{phase}-{attempt}"


def job_dir(run_dir: Path, job: Job) -> Path:
    return attempt_jobs_dir(run_dir, job.node, job.phase, job.attempt) / job.id


def _rows(result: dict) -> list[dict]:
    if isinstance(result.get("items"), list):
        return result["items"]
    if isinstance(result.get("answers"), list):
        return [{"index": n, **row} for n, row in enumerate(result["answers"])]
    return [{"path": path, **row} for path, row in (result.get("clips") or {}).items()]


def summarize(result: dict) -> dict:
    """What a caller is told of a finished job: how many items, how many failed and the first errors."""
    rows = _rows(result)
    failed = [row for row in rows if "error" in row]
    return {"items": len(rows), "failed": len(failed),
            "errors": [{"item": row.get("index", row.get("path")), "error": str(row["error"])[:300]}
                       for row in failed[:SHOWN]]}


class JobQueue:
    """Serialize GPU jobs under gpu_lock and expose results/cancellation only to the submitting token.
    Token revocation cancels that phase's jobs."""

    def __init__(self, run_dir: Path, gpu_lock: threading.Lock, wait_cap_s: float,
                 require_free: Callable[[Any], None] = lambda caller: None, health: ToolHealth | None = None,
                 touch: Callable[[], None] = lambda: None) -> None:
        """`touch`: called on each job's progress."""
        self.gpu_lock, self.wait_cap_s = gpu_lock, float(wait_cap_s)
        self.run_dir, self.touch = Path(run_dir), touch
        self.require_free = require_free          # raises when the GPUs are in use: the job then fails
        self.health = health or ToolHealth()
        self._backends: dict[str, JobBackend] = {}
        self._jobs: dict[str, Job] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._cond = threading.Condition()
        self._todo: "queue.Queue[str | None]" = queue.Queue()
        self._worker = telemetry.thread(self._loop, "ar-gpu-jobs")
        self._worker.start()

    def register(self, backend: JobBackend) -> None:
        self._backends[backend.name] = backend

    @property
    def backends(self) -> dict[str, JobBackend]:
        return dict(self._backends)

    def _own(self, caller, job_id: str) -> Job:
        """The caller's job with this id, or with this unique id prefix (8+ characters)."""
        mine = {i: j for i, j in self._jobs.items() if j.token == caller.token}
        if job_id in mine:
            return mine[job_id]
        matches = [i for i in mine if len(job_id) >= 8 and i.startswith(job_id)]
        if len(matches) == 1:
            return mine[matches[0]]
        if matches:
            raise ToolError(f"job id prefix {job_id!r} matches {len(matches)} jobs: {', '.join(matches)}")
        raise ToolError(f"no job {job_id!r} for this caller; yours: {', '.join(mine) or 'none'}")

    def _view(self, job: Job) -> dict:
        # args are left out: the caller sent them, and echoing every item on each poll only fills its context
        return {key: getattr(job, key) for key in ("id", "backend", "node", "state", "progress", "result_file",
                                                   "summary", "error", "created", "started", "finished")}

    def submit(self, caller, backend_name: str, args: dict) -> str:
        if backend_name not in self._backends:
            raise ToolError(f"generator {backend_name!r} is not enabled on this run")
        job = Job(id=uuid.uuid4().hex, backend=backend_name, args=dict(args),
                  node=caller.node, token=caller.token, caller=caller, phase=caller.phase, attempt=caller.attempt)
        job.span = telemetry.start(f"job.{self._backends[backend_name].tool}",
                                   {"job": job.id, "backend": backend_name, "args": job.args})
        with self._cond:
            self._jobs[job.id] = job
            self._cancel[job.id] = threading.Event()
        self._todo.put(job.id)
        return job.id

    def submitted(self, caller, backend_name: str, args: dict) -> dict:
        """{job_id} of a newly queued job of a tool that loads its model for every job, with a note when the
        caller already sent that tool other jobs within REPEAT_WINDOW_S."""
        with self._cond:                          # one count per job, even for calls at the same moment
            recent = sum(j.token == caller.token and j.backend == backend_name and
                         time.time() - j.created < REPEAT_WINDOW_S for j in self._jobs.values())
            out = {"job_id": self.submit(caller, backend_name, args)}
        if recent:
            out["note"] = (f"This is job {recent + 1} of {backend_name} in the last {REPEAT_WINDOW_S // 60} minutes. "
                           "Every job loads the model again, which is very expensive; items sent in one job share "
                           "one load.")
        return out

    def status(self, caller, job_id: str) -> dict:
        with self._cond:
            return self._view(self._own(caller, job_id))

    def wait(self, caller, job_id: str, timeout_s: float) -> dict:
        # A client can send nan/inf; min() and max() would pass nan through and never time out.
        timeout_s = float(timeout_s)
        capped = self.wait_cap_s if not math.isfinite(timeout_s) else max(0.0, min(timeout_s, self.wait_cap_s))
        deadline = time.monotonic() + capped
        with self._cond:
            job = self._own(caller, job_id)
            while job.state not in _TERMINAL:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            return self._view(job)

    def cancel(self, caller, job_id: str) -> dict:
        with self._cond:
            job = self._own(caller, job_id)
            self._cancel_locked(job)
            return self._view(job)

    def cancel_for_token(self, token: str) -> int:
        with self._cond:
            live = [j for j in self._jobs.values() if j.token == token and j.state not in _TERMINAL]
            for job in live:
                self._cancel_locked(job)
            return len(live)

    def drain(self, token: str) -> None:
        """After cancel_for_token(): until every job of the token has finished."""
        with self._cond:
            while any(j.token == token and j.state not in _TERMINAL for j in self._jobs.values()):
                self._cond.wait()

    def _cancel_locked(self, job: Job) -> None:
        """Under `_cond`. A queued job ends here; a running one ends when its backend returns."""
        if job.state in _TERMINAL:
            return
        with telemetry.span("job.cancel", {"job": job.id}) as sp:
            self._cancel[job.id].set()
            if job.state == "queued":
                self._finalize(job, "canceled")
            sp.output = {"state": job.state}

    def _finalize(self, job: Job, state: str, error: str | None = None, exc: BaseException | None = None,
                  result: dict | None = None) -> None:
        """Under `_cond`: make `job` final and end its span; a no-op for a job already final."""
        if job.state in _TERMINAL:
            return
        job.state, job.error, job.finished = state, error, time.time()
        self._cond.notify_all()
        if job.span is not None:
            job.span.end(_STATUS[state], {"state": state, "error": error, "result_file": job.result_file,
                                          "summary": job.summary, "result": result}, exc)

    def shutdown(self) -> None:
        with self._cond:
            for job in self._jobs.values():
                if job.state not in _TERMINAL:
                    self._cancel_locked(job)
        self._todo.put(None)
        self._worker.join(timeout=_SHUTDOWN_JOIN_S)
        if self._worker.is_alive():
            raise RuntimeError(
                f"GPU job worker did not stop within {_SHUTDOWN_JOIN_S}s of shutdown; "
                "a job may still be holding a GPU"
            )

    def _loop(self) -> None:
        while True:
            job_id = self._todo.get()
            if job_id is None:
                return
            with self._cond:
                job = self._jobs[job_id]
            with telemetry.use(job.span):
                try:
                    self._run_one(job)
                except Exception as exc:                      # noqa: BLE001 -- fail this job, keep the worker
                    self._end(job, f"{type(exc).__name__}: {exc}", exc)
                    self._record(job)
                finally:
                    self._end(job, "the GPU job worker stopped")   # a BaseException ends the thread: drain() must return

    def _end(self, job: Job, error: str, exc: BaseException | None = None) -> None:
        """Fail `job` unless it is already final."""
        with self._cond:
            self._finalize(job, "failed", error, exc)

    def _run_one(self, job: Job) -> None:
        cancel = self._cancel[job.id]

        def report(progress: dict) -> None:
            with self._cond:
                job.progress = dict(progress)
                self._cond.notify_all()
            self.touch()

        result, error, failure, raised = None, None, None, None
        with telemetry.span("job.gpu_lock") as sp:          # its start: when the worker took the job
            self.gpu_lock.acquire()
            sp.output = {"held": True}
        try:
            # Running starts once the GPUs are held, so gpu_seconds excludes the lock
            # wait; a job cancelled before or during that wait is already final.
            with self._cond:
                if job.state != "queued":
                    return
                job.state, job.started = "running", time.time()
                self._cond.notify_all()
            try:
                self.require_free(job.caller)
                result = self._backends[job.backend].run(job, cancel, report)
                final = "done"
            except Exception as exc:                      # noqa: BLE001 -- a job failure, not a crash
                final, error, failure, raised = "failed", f"{type(exc).__name__}: {exc}", exc, exc
        finally:
            self.gpu_lock.release()
        result_file = summary = None
        if result is not None:
            summary = summarize(result)
            try:
                result_file = publish(job.caller, f"{job.backend}-{job.id}", result)
            except OSError as exc:                        # the phase ended and took its staging with it
                final, error, raised = "failed", f"the result could not be written: {type(exc).__name__}: {exc}", exc
                failure = exc if disk_fault(exc) else None
        if cancel.is_set():                               # its phase ended or the agent cancelled it
            final = "canceled"
        else:
            self._judge(job, final, failure, result)
        with self._cond:
            job.result_file, job.summary = result_file, summary
            self._finalize(job, final, error, raised, result)
        self._record(job)

    def _record(self, job: Job) -> None:
        """The finished job's activity row; a failed write stops the caller's phase."""
        tool = self._backends[job.backend].tool
        try:
            add_activity(self.run_dir, node=job.node, phase=job.phase, attempt=job.attempt, kind="job", name=tool,
                         ok=job.state == "done", detail=job.state)
        except KernelFault as exc:
            telemetry.error(exc, "the phase stops")
            job.caller.fail(f"{tool} job: {exc}")

    def _judge(self, job: Job, final: str, failure: Exception | None, result: dict | None) -> None:
        """Counts toward "<tool> job" failures: a job that raised (not a ToolError), or one whose items all
        failed, leaving out those whose input was bad. A disk error or KernelFault stops the phase."""
        key = f"{self._backends[job.backend].tool} job"
        if failure is not None and not isinstance(failure, ToolError):
            fault_or_count(job.caller, self.health, key, failure)
        rows = [row for row in (_rows(result) if final == "done" and result is not None else [])
                if not str(row.get("error", "")).startswith("input:")]
        chosen = "ok" if any("error" not in row for row in rows) else "failed" if rows else "no verdict"
        telemetry.decision("job.health", {"tool": key, "rows": len(rows), "failed": sum("error" in r for r in rows)},
                           ["ok", "failed", "no verdict"], chosen,
                           {"ok": "an item succeeded", "failed": "every item whose input was good failed",
                            "no verdict": "no item with good input"}[chosen])
        if chosen == "ok":
            self.health.ok(key)
        elif chosen == "failed":
            self.health.failed(key, str(rows[0]["error"])[:300])


def run_cancellable(env: str, args: list[str], *, cwd: Path, cancel: threading.Event,
                    extra_env: dict | None = None, log_path: Path, poll_s: float = _DEFAULT_POLL_S) -> int:
    """Run a GPU job's command via `run_in_env`, killing its whole process group on cancel.
    Backends launch every command through this. Returns the exit code, or -15 whenever `cancel`
    caused the kill (also when the job ignored SIGTERM and needed SIGKILL)."""
    result = run_in_env(env, args, cwd=cwd, extra_env=extra_env, log_path=log_path,
                        cancel=cancel, poll_s=poll_s)
    return -15 if result.cancelled else result.returncode


def register_job_tools(mcp, kit, q: JobQueue) -> None:
    @mcp.tool(name="job_status", description="State and progress of a GPU job and, once it finished, "
              "`result_file` (the full result as JSON, under /workspace/staging/results/) and `summary` (items, "
              "how many failed, the first errors). To wait for a job, call job_wait.")
    async def job_status(job_id: Annotated[str, Field(description="the job_id a GPU tool returned (its first 8 characters are enough)")], ctx: Context) -> dict[str, Any]:
        return await kit.call(ctx, "job_status", {"job_id": job_id}, lambda c: q.status(c, job_id))

    @mcp.tool(name="job_wait", description=f"Wait for a GPU job, at most {q.wait_cap_s:.0f} s per call; returns "
              "state 'running' if it has not finished: call again to keep waiting. A finished job gives "
              "`result_file` and `summary` as job_status does.")
    async def job_wait(job_id: Annotated[str, Field(description="the job_id a GPU tool returned (its first 8 characters are enough)")], ctx: Context,
                       timeout_s: Annotated[float, Field(description="seconds to wait; call again if the job is still running")] = 300) -> dict[str, Any]:
        return await kit.call(ctx, "job_wait", {"job_id": job_id, "timeout_s": timeout_s},
                              lambda c: q.wait(c, job_id, timeout_s))

    @mcp.tool(name="job_cancel", description="Cancel a queued or running GPU job.")
    async def job_cancel(job_id: Annotated[str, Field(description="the job_id a GPU tool returned (its first 8 characters are enough)")], ctx: Context) -> dict[str, Any]:
        return await kit.call(ctx, "job_cancel", {"job_id": job_id}, lambda c: q.cancel(c, job_id))
