"""Answer stand-alone questions, each with its images, through a fresh local vision server per job."""
from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import Context
from PIL import Image

from .. import fs, telemetry
from ..subproc import free_port
from .answer_cache import AnswerCache
from .context import PathError, clip_host_path, container_path, input_error, open_file
from .gpu_jobs import items_schema, prepare_media, run_bridge
from .server import ToolError, listed, refuse
from .vllm_server import concurrent_requests, gpu_memory_mib, serve_command

TOOL = "batched_ask"
BRIDGE = Path(__file__).resolve().parents[1] / "bridges" / "ask_vllm.py"


def downscaled(caller, path: str, side: int) -> bytes:
    """The image file as a JPEG of at most `side` px on its longer side."""
    with open(open_file(caller, clip_host_path(caller, path)), "rb") as handle:
        data = handle.read()
    telemetry.keep(path, data, "read")
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        im.thumbnail((side, side))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=90)
    return out.getvalue()


class BatchedAskBackend:
    """JobQueue backend for batched_ask. Args: {"queries": [{"question": str, "images": [container paths]}]}.
    Result: {"answers": [{"answer"} | {"error"}], "load_s", "gpu_memory_mib", "gpu_memory_released"}."""
    name = tool = TOOL

    def __init__(self, cfg, run_dir: Path, gpus: list[int], registry, gpu_memory=gpu_memory_mib) -> None:
        self.cfg, self.run_dir, self.gpus = cfg, Path(run_dir), list(gpus)
        self.registry, self.gpu_memory = registry, gpu_memory
        self.block = cfg.get(TOOL)
        self.max_queries = int(self.block["max_queries"])
        self.max_images = int(self.block["max_images_per_query"])
        self.max_side = int(self.block["max_image_side"])

    def server_command(self, port: int, media_dir: Path) -> list[str]:
        return serve_command(self.cfg.get("captioner"), self.gpus, port, "asker", media_dir,
                             mm_limits={"image": self.max_images, "video": 0})

    def run(self, job, cancel: threading.Event, report) -> dict:
        c = self.cfg.get("captioner")
        caller, work, media = prepare_media(self, job)
        queries = job.args["queries"]
        cache = AnswerCache(self.run_dir, TOOL, {"model": c["model"], "reasoning_effort": self.block["reasoning_effort"]})
        results: dict[int, dict] = {}
        items, keys = [], {}
        for i, query in enumerate(queries):
            files, images = [], []
            try:
                for k, path in enumerate(query["images"]):
                    dst = media / f"{i}_{k}.jpg"
                    images.append(downscaled(caller, path, self.max_side))
                    fs.write_bytes(dst, images[-1])
                    files.append(str(dst))
            except (PathError, OSError, ValueError, Image.DecompressionBombError) as exc:
                telemetry.error(exc, "the query's input error")
                results[i] = {"error": input_error(exc)[:500]}
                continue
            keys[i] = cache.key(query["question"], *images)
            if (got := cache.get(keys[i], job=job.id, query=i)) is not None:
                results[i] = {"answer": got["answer"]}
                continue
            items.append({"index": i, "question": query["question"], "images": files})
        ran = {"ready": None, "gpu_memory_mib": None, "gpu_memory_released": None}
        try:
            if items:
                port = free_port()
                spec = {"bridge": BRIDGE, "env": c["env"], "job": {
                    "serve": {"argv": self.server_command(port, media), "env": {"HF_HUB_OFFLINE": "1"}, "port": port},
                    "concurrent_requests": concurrent_requests(c, self.gpus),
                    **{k: self.block[k] for k in ("request_timeout_s", "reasoning_effort")}}}

                def row(m: dict) -> dict:     # the agent gets the answer; the reasoning stays in the messages
                    if not m["ok"]:
                        return {"error": m["error"][:500]}     # whole in telemetry
                    cache.put(keys[m["index"]], {"answer": m["info"]["answer"], "job": job.id})
                    return {"answer": m["info"]["answer"]}

                ran = run_bridge(self, job, work, spec, items, cancel, report, row, done=len(results))
                for i, r in ran["rows"].items():
                    results[i] = {"error": r["error"]} if "index" in r else r
        finally:
            fs.rmtree(media, ignore_errors="the job's own copies")
        ready = ran["ready"]
        return {"answers": [results[i] for i in range(len(queries))],
                "load_s": ready["info"]["load_s"] if ready else None,
                "gpu_memory_mib": ran["gpu_memory_mib"], "gpu_memory_released": ran["gpu_memory_released"]}


def check_query(caller, query, max_images: int) -> None:
    """One query. Raises ToolError with what is wrong."""
    if not (isinstance(query, dict) and set(query) <= {"question", "images"} and isinstance(query.get("question"), str)):
        raise ToolError("a query is {'question': text, 'images': [paths]}; images is optional")
    if not query["question"].strip():
        raise ToolError("question is empty")
    images = query.get("images") or []
    if not (isinstance(images, list) and all(isinstance(p, str) for p in images)):
        raise ToolError("images must be a list of paths")
    if len(images) > max_images:
        raise ToolError(f"at most {max_images} images per query: got {len(images)}")
    for path in images:
        try:
            with Image.open(clip_host_path(caller, path)) as im:
                im.verify()
        except PathError as exc:
            raise ToolError(f"{path}: {exc}") from exc
        except Exception as exc:                    # noqa: BLE001 -- PIL raises many types on a bad file
            raise ToolError(f"{path} cannot be read as an image: {type(exc).__name__}: {exc}"[:300]) from exc


def submit(q, caller, queries) -> dict:
    """Validate a batched_ask call and queue its job; returns {"job_id"} and, on a repeat, a "note"."""
    queries = listed(caller, queries, "queries")
    if not queries:
        raise ToolError("queries is empty")
    backend = q.backends[TOOL]
    if len(queries) > backend.max_queries:
        raise ToolError(f"at most {backend.max_queries} queries per job: got {len(queries)}; send the rest in "
                        "another job")
    bad = {}
    for n, query in enumerate(queries):
        try:
            check_query(caller, query, backend.max_images)
        except ToolError as exc:
            telemetry.error(exc, "a bad item")
            bad[n] = str(exc)
    refuse(caller, TOOL, queries, bad)
    return q.submitted(caller, TOOL, {"queries": [
        {"question": query["question"], "images": [container_path(p) for p in query.get("images") or []]}
        for query in queries]})


Queries = Annotated[list[dict[str, Any]] | str, items_schema("the queries, one item each", {
    "question": {"type": "string",
                 "description": "the whole question: the model sees nothing else of your conversation"},
    "images": {"type": "array", "items": {"type": "string"},
               "description": "image files under /workspace to show with the question"}},
    ["question"])]


def register_batched_ask_tool(mcp, kit, q) -> None:
    """Registers the tool when its backend is on the queue."""
    b = q.backends.get(TOOL)
    if b is None:
        return

    @mcp.tool(name=TOOL, description="Ask a vision-language model many questions in one job. Every query stands "
              "alone: the model sees only its `question` and `images`, nothing of your conversation and nothing "
              f"of the other queries. `images`: at most {b.max_images} image files under /workspace per query "
              f"(relative paths resolve against /workspace), each downscaled to at most {b.max_side} px on its "
              f"longer side. At most {b.max_queries} queries per job. A GPU job: returns {{job_id}} at once; "
              "collect it with job_wait. Every job expensively loads the model again, so avoid small jobs whenever "
              "possible: send every query in one call. The "
              "finished job's result file (job_wait gives its path) holds `answers`: one {answer} or {error} per "
              "query, in the order given. The model sees still images only: it cannot judge motion, or whether a "
              "clip has a cut, from frames picked out of it. Its answers about still images are not reliable "
              "enough for quality control or measurement: do not use them as the sole evidence to check, time, or "
              "filter clips.")
    async def batched_ask(queries: Queries, ctx: Context) -> dict[str, Any]:
        return await kit.call(ctx, TOOL, {"queries": queries}, lambda c: submit(q, c, queries))
