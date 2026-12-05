"""GpuJob plumbing with a fake bridge (no GPU)."""
from conftest import job_result, job_folder
import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

from ar_kernel.config import KernelConfig
from ar_kernel.tools.context import TokenRegistry
from ar_kernel.tools.gpu_jobs import GpuJob, register_gpu_tools, split_gpus
from ar_kernel.tools.jobs import JobQueue
from ar_kernel.tools.server import ToolError, ToolKit, new_mcp
from tests.conftest import make_mp4

FAKE = Path(__file__).parent / "fixtures" / "fake_bridge.py"


class FakeJob(GpuJob):
    name = tool = "rollout_fake"
    kind, generator = "rollout", "fake-gen"
    file_keys = ("src",)

    def check_args(self, args):
        if not args.get("items"):
            raise ToolError("items is empty")

    def prepare(self, job, items, work):
        return {"bridge": FAKE, "env": "autoresearcher", "job": {"groups": split_gpus(self.gpus, 1, len(self.gpus))}}

    def finish(self, job, item, outputs, info, out):
        return {"video": outputs["video"],
                "annotation": self.write_annotation(out, item, {"scene_prompt": item.get("prompt", "x")})}


@pytest.fixture
def env(tmp_path):
    reg = TokenRegistry()
    q = JobQueue(tmp_path / "run", threading.Lock(), wait_cap_s=120)
    ws, staging = tmp_path / "ws", tmp_path / "staging"
    ws.mkdir(); staging.mkdir()
    make_mp4(ws / "a.mp4", seconds=2.5, fps=24, width=736, height=414)
    q.register(FakeJob(KernelConfig.load(), tmp_path / "run", [0, 1, 4, 5], reg,
                       gpu_memory=lambda g: {i: 100 for i in g}))
    caller = reg.issue(node="n1", phase="improve_recipe", attempt=1, workspace_host=ws, staging_host=staging)
    yield q, caller, ws, staging, tmp_path / "run"
    q.shutdown()


def submit(q, caller, items, **params):
    return q.backends["rollout_fake"].submit(q, caller, {"items": items, **params})


def test_split_gpus():
    assert split_gpus([0, 1, 4, 5], 1, 4) == [[0], [1], [4], [5]]
    assert split_gpus([0, 1, 4, 5], 2, 2) == [[0, 1], [4, 5]]
    assert split_gpus([0, 1, 4, 5], 1, 2) == [[0], [1]]
    assert split_gpus([0, 1, 2], 2, 1) == [[0, 1]]
    with pytest.raises(ValueError, match="do not fit"):
        split_gpus([0, 1, 2], 2, 2)


def _dead(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def pids(run, job_id) -> list[int]:
    return [int(p.name) for p in (job_folder(run, job_id) / "pids").iterdir()]


def test_items_fan_out_one_worker_per_gpu_and_publish_candidates(env):
    q, caller, ws, staging, run = env
    items = [{"src": "a.mp4", "prompt": f"p{i}", "seed": i} for i in range(6)]
    out = q.wait(caller, submit(q, caller, items)["job_id"], 120)
    assert out["state"] == "done", out
    got = job_result(out)["items"]
    assert [g["index"] for g in got] == list(range(6))
    c = got[0]["candidate"]
    job = out["id"]
    assert c["video"] == f"/workspace/staging/rollouts/{job}/0.mp4"
    assert (staging / "rollouts" / job / "0.mp4").is_file()
    assert c["annotation"] == f"/workspace/staging/rollouts/{job}/0.annotation.json"
    assert json.loads((staging / "rollouts" / job / "0.annotation.json").read_text()) == {"scene_prompt": "p0"}
    assert c["derived_from"] == {"kind": "model", "name": "fake-gen"}
    assert set(c) == {"video", "annotation", "derived_from"}
    assert got[0]["worker"]["gpus"] == "0" and got[1]["worker"]["gpus"] == "1" and got[4]["worker"]["gpus"] == "0"
    assert got[5]["worker"] == {"rank": 1, "gpus": "1"}
    work = job_folder(run, job)
    assert not (work / "in").exists() and not (work / "out").exists()
    assert sorted(p.name for p in work.glob("messages*.jsonl")) == [f"messages-{r}.jsonl" for r in range(4)] + [
        "messages.jsonl"]                                        # the bridge's own: each worker's exit code
    assert (work / "logs" / "5.log").read_text() == "item 5\n" and (work / "logs" / "worker3.log").exists()
    assert json.loads((work / "job.json").read_text())["groups"] == [[0], [1], [4], [5]]
    assert job_result(out)["gpu_memory_released"] is True


def test_a_disk_error_placing_an_output_stops_the_phase_after_killing_the_bridge(env, monkeypatch):
    q, caller, ws, staging, run = env
    import errno
    from ar_kernel import telemetry
    from ar_kernel.telemetry import tree
    from ar_kernel.tools import gpu_jobs
    telemetry.open(run)
    telemetry.start("ar.run")

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(gpu_jobs.fs, "place", full)
    t0 = time.monotonic()
    job_id = submit(q, caller, [{"src": "a.mp4"}, {"src": "a.mp4", "sleep": 300}])["job_id"]
    out = q.wait(caller, job_id, 120)
    assert out["state"] == "failed" and "No space left" in out["error"] and time.monotonic() - t0 < 60
    assert caller.fault.event.is_set()
    assert all(_dead(pid) for pid in pids(run, job_id))         # the GPU lock is released only after this
    items = [n for n in tree.load(run).spans.values() if n.start["name"] == "job.item"]
    assert items and all(n.end is not None for n in items)       # ar saw the job end: no item span stays open


def test_item_failures_crashes_and_cut_messages_are_item_errors(env):
    q, caller, ws, staging, run = env
    items = [{"src": "a.mp4"}, {"src": "a.mp4", "fail": True}, {"src": "a.mp4", "crash": True}, {"src": "a.mp4"},
             {"src": "a.mp4"}, {"src": "a.mp4"}, {"src": "a.mp4"}, {"src": "a.mp4", "truncate": True}]
    out = q.wait(caller, submit(q, caller, items)["job_id"], 120)
    assert out["state"] == "done"
    by = {i["index"]: i for i in job_result(out)["items"]}
    assert "candidate" in by[0] and "candidate" in by[3] and "candidate" in by[4] and "candidate" in by[5]
    assert by[1]["error"] == "ValueError: boom"                  # the traceback stays in the messages file
    assert by[2]["error"].startswith("worker 2 started this item but ended without its result (exit code 3); "
                                     "log tail:\nitem 2\ndying")
    assert by[6]["error"] == "not run: worker 2 ended while working on item 2 (exit code 3); see item 2's error"
    assert by[7]["error"].startswith("worker 3 started this item but ended without its result (exit code 0); "
                                     "log tail:")                                           # a cut last line
    assert "---" not in by[2]["error"] and str(run) not in by[2]["error"]


def test_an_item_with_a_log_per_rank_gets_each_tail_under_its_file_name(tmp_path):
    from ar_kernel.tools.gpu_jobs import _unfinished
    logs = [str(tmp_path / f"0.rank{r}.log") for r in range(2)]
    for r, p in enumerate(logs):
        Path(p).write_text(f"rank {r} said")
    rows = _unfinished(tmp_path, [{"index": 0}, {"index": 1}], {}, {0: {"log": logs}}, {}, 1, 0)
    assert rows[0]["error"] == ("worker 0 started this item but ended without its result (exit code 1); log tails:\n"
                                "--- 0.rank0.log ---\nrank 0 said\n--- 0.rank1.log ---\nrank 1 said")
    assert rows[1]["error"] == "not run: worker 0 ended while working on item 0 (exit code 1); see item 0's error"


def test_a_log_tail_is_shown_once_and_later_rows_point_to_it(tmp_path):
    from ar_kernel.tools.gpu_jobs import _unfinished
    (tmp_path / "server.log").write_text("CUDA error")
    started = {i: {"log": str(tmp_path / "server.log")} for i in (0, 1)}
    rows = _unfinished(tmp_path, [{"index": i} for i in range(4)], {3: {"index": 3}}, started, {}, -9, 0)
    assert rows == {0: {"index": 0, "error": "worker 0 started this item but ended without its result "
                                             "(exit code -9); log tail:\nCUDA error"},
                    1: {"index": 1, "error": "worker 0 started this item but ended without its result "
                                             "(exit code -9); see item 0's error"},
                    2: {"index": 2, "error": "not run: worker 0 ended while working on items 0, 1 (exit code -9); "
                                             "see their errors"}}


def test_a_bridge_that_fails_before_any_item_gives_every_item_its_error(env):
    q, caller, ws, staging, run = env
    out = q.wait(caller, submit(q, caller, [{"src": "a.mp4"}] * 2, fake="exit_early")["job_id"], 120)
    assert out["state"] == "done"
    for row in job_result(out)["items"]:
        w = row["index"]
        assert row["error"] == f"not run: worker {w} ended before starting any item (exit code 2); log tail:\ncannot start\n"


def test_what_the_bridge_leaves_running_is_killed(env):
    q, caller, ws, staging, run = env
    out = q.wait(caller, submit(q, caller, [{"src": "a.mp4"}], fake="orphan")["job_id"], 120)
    assert out["state"] == "done" and "candidate" in job_result(out)["items"][0]
    assert _dead(int((job_folder(run, out["id"]) / "orphan.pid").read_text()))


def test_only_files_under_the_jobs_output_folder_are_published(env, tmp_path):
    q, caller, ws, staging, run = env
    backend = q.backends["rollout_fake"]
    elsewhere = tmp_path / "weights.bin"
    elsewhere.write_bytes(b"w")
    backend.finish = lambda job, item, outputs, info, out: {"video": elsewhere}
    out = q.wait(caller, submit(q, caller, [{"src": "a.mp4"}])["job_id"], 120)
    assert "is not under the job's output folder" in job_result(out)["items"][0]["error"]
    assert elsewhere.stat().st_nlink == 1


def test_progress_counts_finished_items(env):
    q, caller, ws, staging, run = env
    job_id = submit(q, caller, [{"src": "a.mp4"}, {"src": "a.mp4", "sleep": 300}])["job_id"]
    deadline = time.monotonic() + 60
    while q.status(caller, job_id)["progress"] != {"done": 1, "total": 2} and time.monotonic() < deadline:
        time.sleep(0.2)
    assert q.status(caller, job_id)["progress"] == {"done": 1, "total": 2}
    q.cancel(caller, job_id)
    assert q.wait(caller, job_id, 120)["state"] == "canceled"


def test_a_slow_job_runs_to_its_end(env):
    q, caller, ws, staging, run = env
    assert not hasattr(q.backends["rollout_fake"], "timeout_s")
    job_id = submit(q, caller, [{"src": "a.mp4", "sleep": 3}])["job_id"]
    out = q.wait(caller, job_id, 60)
    assert out["state"] == "done", out
    assert "candidate" in job_result(out)["items"][0]


def test_missing_or_escaping_input_is_refused_at_submit(env):
    q, caller, ws, staging, run = env
    with pytest.raises(ToolError):
        submit(q, caller, [{"src": "nope.mp4"}])
    with pytest.raises(ToolError):
        submit(q, caller, [{"src": "/etc/passwd"}])
    with pytest.raises(ToolError):
        submit(q, caller, [])


def test_a_planted_link_in_staging_fails_the_item_not_the_host(env, tmp_path):
    q, caller, ws, staging, run = env
    outside = tmp_path / "outside"; outside.mkdir()
    job_id = submit(q, caller, [{"src": "a.mp4", "sleep": 2}])["job_id"]
    (staging / "rollouts").mkdir()
    (staging / "rollouts" / job_id).symlink_to(outside)        # swapped in while the job runs
    out = q.wait(caller, job_id, 120)
    assert "error" in job_result(out)["items"][0]
    assert list(outside.iterdir()) == []


def test_cancel_kills_every_worker(env):
    q, caller, ws, staging, run = env
    job_id = submit(q, caller, [{"src": "a.mp4", "sleep": 300} for _ in range(4)])["job_id"]
    deadline = time.monotonic() + 30
    while (not (job_folder(run, job_id) / "pids").is_dir() or len(pids(run, job_id)) < 5) \
            and time.monotonic() < deadline:
        time.sleep(0.2)
    running = pids(run, job_id)
    assert len(running) == 5                                     # the bridge and its 4 workers
    q.cancel(caller, job_id)
    out = q.wait(caller, job_id, 120)
    assert out["state"] == "canceled"
    assert [i["error"] for i in job_result(out)["items"]] == ["canceled before this item finished"] * 4
    assert all(_dead(pid) for pid in running)


def test_registration_exposes_only_tools_for_backends_on_the_queue(env):
    q, caller, ws, staging, run = env

    class Wan22Fake(FakeJob):
        name = tool = "rollout_wan22"

    q.register(Wan22Fake(KernelConfig.load(), run, [0, 1, 4, 5], TokenRegistry(),
                         gpu_memory=lambda g: {i: 100 for i in g}))
    reg = TokenRegistry()
    kit, mcp = ToolKit(reg, run), new_mcp(reg)
    register_gpu_tools(mcp, kit, q)
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert "rollout_wan22" in names                     # registered backend: the tool appears
    assert "annotate_camera" not in names and "generate_images" not in names   # not registered: absent


def test_commanded_camera_is_published_under_its_own_name_not_as_pose(env):
    """rollout_alayaworld's commanded camera path is metadata: its own file, never the pose role."""
    import numpy as np
    q, caller, ws, staging, run = env
    backend = q.backends["rollout_fake"]

    def finish(job, item, outputs, info, out):
        np.savez(out / f"{item['index']}.cmd.npz", cam_c2w=np.tile(np.eye(4), (3, 1, 1)))
        return {**FakeJob.finish(backend, job, item, outputs, info, out),
                "commanded_camera": out / f"{item['index']}.cmd.npz"}
    backend.finish = finish
    out = q.wait(caller, submit(q, caller, [{"src": "a.mp4", "seed": 1}])["job_id"], 120)
    assert out["state"] == "done", out
    c, job = job_result(out)["items"][0]["candidate"], out["id"]
    assert c["commanded_camera"] == f"/workspace/staging/rollouts/{job}/0.commanded_camera.npz"
    assert (staging / "rollouts" / job / "0.commanded_camera.npz").is_file()
    assert "pose" not in c and c["video"] == f"/workspace/staging/rollouts/{job}/0.mp4"


# ---- build_gpu_backends: the services a run gets ----

def toggled_cfg(annotate=True, images=True, alaya=True, wan=True, ltx=True, h3=True):
    import copy
    base = KernelConfig.load()
    raw = copy.deepcopy(base.raw)
    raw["annotate"]["enabled"], raw["images"]["enabled"] = annotate, images
    g = raw["generators"]
    g["alayaworld"]["enabled"] = alaya
    g["alayaworld"].pop("variants", None)
    g["wan22"]["enabled"] = wan
    g["ltx25"]["enabled"] = ltx
    g["h3"]["enabled"] = h3
    return KernelConfig(raw=raw, repo_root=base.repo_root)


@pytest.mark.parametrize("kw,expected", [
    ({}, {"annotate_camera", "generate_images", "rollout_alayaworld", "rollout_wan22", "rollout_ltx25", "rollout_h3"}),
    ({"annotate": False, "images": False, "alaya": False, "wan": False, "ltx": False, "h3": False}, set()),
    ({"alaya": True, "wan": False, "ltx": True, "h3": False},
     {"annotate_camera", "generate_images", "rollout_alayaworld", "rollout_ltx25"}),
    ({"annotate": False, "alaya": False, "ltx": False, "h3": False}, {"generate_images", "rollout_wan22"}),
])
def test_build_gpu_backends_returns_exactly_the_enabled_backends_plus_the_captioner(tmp_path, kw, expected):
    from ar_kernel.tools.gpu_jobs import build_gpu_backends
    names = [b.name for b in build_gpu_backends(toggled_cfg(**kw), tmp_path / "run", [0, 1, 2, 3],
                                                TokenRegistry())]
    assert sorted(names) == sorted(expected | {"caption_videos", "locate_events", "batched_ask"})     # always present


def test_the_default_config_has_wan_off_and_ltx_on(tmp_path):
    from ar_kernel.tools.gpu_jobs import build_gpu_backends
    cfg = KernelConfig.load()
    backends = {b.name: b for b in build_gpu_backends(cfg, tmp_path / "run", [0, 1, 2, 3], TokenRegistry())}
    assert "rollout_wan22" not in backends and "rollout_alayaworld" in backends
    assert backends["rollout_ltx25"].generator == "ltx-2.5-dev"


def test_listed_tools_show_only_enabled_tools(tmp_path):
    from ar_kernel.tools.captioner import register_caption_tool
    from ar_kernel.tools.gpu_jobs import build_gpu_backends
    reg = TokenRegistry()
    q = JobQueue(tmp_path / "run", threading.Lock(), wait_cap_s=60)
    try:
        for b in build_gpu_backends(toggled_cfg(images=False, wan=False, h3=False),
                                    tmp_path / "run", [0, 1, 2, 3], reg):
            q.register(b)
        kit, mcp = ToolKit(reg, tmp_path / "run"), new_mcp(reg)
        register_gpu_tools(mcp, kit, q)
        register_caption_tool(mcp, kit, q)
        tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    finally:
        q.shutdown()
    assert set(tools) == {"annotate_camera", "rollout_alayaworld", "rollout_ltx25", "caption_videos"}
    assert "variant" not in tools["rollout_ltx25"].input_schema["properties"]


# ---- item schemas: the listed tools say each item field's type ----

def _listed_tools(tmp_path):
    from ar_kernel.tools.gpu_jobs import build_gpu_backends
    reg = TokenRegistry()
    q = JobQueue(tmp_path / "run", threading.Lock(), wait_cap_s=60)
    try:
        backends = build_gpu_backends(toggled_cfg(), tmp_path / "run", [0, 1, 2, 3], reg)
        for b in backends:
            q.register(b)
        kit, mcp = ToolKit(reg, tmp_path / "run"), new_mcp(reg)
        register_gpu_tools(mcp, kit, q)
        return {t.name: t for t in asyncio.run(mcp.list_tools())}, {b.name: b for b in backends}
    finally:
        q.shutdown()


def test_listed_item_schemas_type_every_field(tmp_path):
    """A real agent sent every value inside an untyped item as a string ("seed": "1")
    while every schema-typed value came as an int: the schema must type the item fields."""
    tools, _ = _listed_tools(tmp_path)
    for name in ("generate_images", "rollout_wan22", "rollout_ltx25"):
        item = tools[name].input_schema["properties"]["items"]["anyOf"][0]["items"]
        assert item["properties"]["seed"]["type"] == "integer", name
        assert item["properties"]["prompt"]["type"] == "string", name
        assert set(item["required"]) == {"prompt", "seed"}, name
    assert tools["rollout_wan22"].input_schema["properties"]["items"]["anyOf"][0]["items"]["properties"]["image"]["type"] == "string"
    key = tools["rollout_ltx25"].input_schema["properties"]["items"]["anyOf"][0]["items"]["properties"]["keyframes"]
    assert key["items"]["properties"]["frame"]["type"] == "integer" and key["items"]["required"] == ["image", "frame"]
    assert key["maxItems"] == 1
    from ar_kernel.data.annotation import ACTIONS, PERSPECTIVES
    h3 = tools["rollout_h3"].input_schema["properties"]["items"]["anyOf"][0]["items"]
    assert set(h3["properties"]) == {"scene_prompt", "character_prompt", "seed", "image", "seconds", "turns"}
    assert set(h3["required"]) == {"scene_prompt", "seed", "turns"}
    assert set(tools["rollout_h3"].input_schema["properties"]) == {"items"}
    alaya = tools["rollout_alayaworld"].input_schema["properties"]["items"]["anyOf"][0]["items"]
    assert set(alaya["properties"]) == {"image", "scene_prompt", "character_prompt", "seed", "subject_mask", "turns"}
    assert set(alaya["required"]) == {"image", "scene_prompt", "seed", "turns"}
    assert set(tools["rollout_alayaworld"].input_schema["properties"]) == {"items", "node"}
    turn = alaya["properties"]["turns"]["items"]
    assert turn == h3["properties"]["turns"]["items"]                  # one turn shape for both tools
    assert set(turn["properties"]) == {"action", "event", "perspective"}
    assert turn["properties"]["action"]["enum"] == list(ACTIONS) and len(ACTIONS) == 17
    assert turn["properties"]["perspective"]["enum"] == list(PERSPECTIVES)
    assert turn["required"] == ["action", "perspective"]
    for field in (*alaya["properties"].values(), *h3["properties"].values(), *turn["properties"].values()):
        assert field["description"]                    # every item field says what it is


@pytest.mark.parametrize("name", ["generate_images", "rollout_wan22", "rollout_ltx25"])
def test_integer_text_seed_is_taken_as_an_int(tmp_path, name):
    _, backends = _listed_tools(tmp_path)
    args = {"items": [{"prompt": "p", "seed": "7"}, {"prompt": "q", "seed": 8}]}
    for item in args["items"]:
        backends[name].check_item(item)
    assert [i["seed"] for i in args["items"]] == [7, 8]


@pytest.mark.parametrize("name", ["generate_images", "rollout_wan22", "rollout_ltx25"])
@pytest.mark.parametrize("seed,match", [("abc", "seed must be an int: got 'abc'"), (1.5, "seed must be an int"),
                                        (True, "seed must be an int"), (None, "seed is missing")])
def test_bad_or_missing_seed_is_refused_clearly(tmp_path, name, seed, match):
    _, backends = _listed_tools(tmp_path)
    item = {"prompt": "p"} if seed is None else {"prompt": "p", "seed": seed}
    with pytest.raises(ToolError, match=match):
        backends[name].check_item(item)


def test_a_prompt_copied_from_the_evaluation_is_refused_before_the_job_is_queued(tmp_path):
    from ar_kernel.config import KernelConfig
    from ar_kernel.isolation import EXCLUDED_PROMPT
    from ar_kernel.tools.images import ImageBackend
    from ar_kernel.tools.server import ToolError
    reg = TokenRegistry()
    caller = reg.issue(node="n1", phase="improve_recipe", attempt=1, workspace_host=tmp_path,
                       staging_host=tmp_path)
    backend = ImageBackend(KernelConfig.load(), tmp_path / "run", [0], reg)

    class Queue:
        submitted = 0

        def submit(self, caller, name, args):
            self.submitted += 1
            return "job1"
    q = Queue()
    copied = "A hall. Torch sconces on both walls cast flickering orange light."
    with pytest.raises(ToolError, match="item 1: " + EXCLUDED_PROMPT) as refused:
        backend.submit(q, caller, {"items": [{"prompt": "a quiet beach", "seed": 1}, {"prompt": copied, "seed": 2},
                                             {"prompt": "", "seed": 3}, {"prompt": "a pier"}]})
    # every bad item in the one refusal, whatever is wrong with each
    assert "3 of 4 items are bad" in str(refused.value)
    assert "item 2: prompt must be a non-empty string" in str(refused.value) and "item 3: seed is missing" in str(refused.value)
    assert q.submitted == 0
    assert backend.submit(q, caller, {"items": [{"prompt": "a quiet beach", "seed": 1}]}) == {"job_id": "job1"}


# ---- max_items: the optional per-job item cap ----

def _capped(tmp_path, cap):
    import copy
    base = KernelConfig.load()
    raw = copy.deepcopy(base.raw)
    raw["annotate"]["max_items"] = cap

    class CappedJob(FakeJob):
        name = tool = "rollout_capped"
        config_key = "annotate"
    return CappedJob(KernelConfig(raw=raw, repo_root=base.repo_root), tmp_path / "run2", [0], TokenRegistry())


def test_a_job_over_max_items_is_refused_whole(env, tmp_path):
    from ar_kernel.tools.gpu_jobs import job_description
    q, caller, ws, staging, run = env
    backend = _capped(tmp_path, 2)
    items = [{"src": "a.mp4", "seed": i} for i in range(3)]
    with pytest.raises(ToolError, match="at most 2 items per job: got 3"):
        backend.submit(q, caller, {"items": items})
    assert not q._jobs                                  # nothing was queued
    assert "At most 2 items per job." in job_description(backend)
    q.register(backend)
    assert backend.submit(q, caller, {"items": items[:2]})["job_id"]      # exactly the cap is accepted


def test_no_max_items_means_no_cap(env):
    from ar_kernel.tools.gpu_jobs import job_description
    q, caller, ws, staging, run = env
    backend = q.backends["rollout_fake"]
    assert backend.max_items is None and "At most" not in job_description(backend)


# ---- keyframes: images an item pins to frames ----

class KeyframeJob(FakeJob):
    name = tool = "rollout_keyed"
    file_keys = ()
    takes_keyframes = True

    def frame_size(self, args):
        return 64, 36

    def check_item(self, item):
        from ar_kernel.tools.gpu_jobs import check_keyframes
        check_keyframes(item)

    def prepare(self, job, items, work):                     # no workers; the fake echoes what was staged
        return {"bridge": FAKE, "env": "autoresearcher"}


@pytest.fixture
def keyed(env):
    from PIL import Image
    q, caller, ws, staging, run = env
    Image.new("RGB", (64, 36), (1, 2, 3)).save(ws / "a.png")
    Image.new("RGB", (64, 36), (9, 9, 9)).save(ws / "b.png")
    q.register(KeyframeJob(KernelConfig.load(), run, [0], q.backends["rollout_fake"].registry,
                           gpu_memory=lambda g: {i: 100 for i in g}))
    return q, caller, q.backends["rollout_keyed"], run


@pytest.mark.parametrize("keyframes, match", [
    ("a.png", "keyframes must be a list"),
    ([{"image": "a.png"}], "each keyframe must be"),
    ([{"image": "a.png", "frame": 0, "strength": 1}], "each keyframe must be"),
    ([{"image": 3, "frame": 0}], "each keyframe must be"),
    ([{"image": "a.png", "frame": True}], "each keyframe must be"),
    ([{"image": "a.png", "frame": -2}], "frame must be -1"),
    ([{"image": "a.png", "frame": 0}, {"image": "b.png", "frame": 5}], "at most one keyframe"),
    ([{"image": "a.mp4", "frame": 0}], "must be an image"),
    ([{"image": "../outside.png", "frame": 0}], "keyframes"),
    ([{"image": "missing.png", "frame": 0}], "keyframes"),
])
def test_bad_keyframes_are_refused_at_submit(keyed, keyframes, match):
    q, caller, backend, _ = keyed
    with pytest.raises(ToolError, match=match):
        backend.submit(q, caller, {"items": [{"keyframes": keyframes, "seed": 1}]})


def test_a_keyframe_image_is_staged(keyed):
    q, caller, backend, run = keyed
    items = [{"keyframes": [{"image": "b.png", "frame": -1}], "seed": 1},
             {"keyframes": [{"image": "a.png", "frame": 5}], "seed": 1},
             {"seed": 1}]
    out = q.wait(caller, backend.submit(q, caller, {"items": items})["job_id"], 120)
    assert out["state"] == "done", out["error"]
    got = job_result(out)["items"]
    staged = got[0]["worker"]["keyframes"]
    assert [k["frame"] for k in staged] == [-1]
    assert all(f"/jobs/n1/improve_recipe-1/{out['id']}/in/0_keyframe" in k["image"] for k in staged)
    assert got[2]["worker"]["keyframes"] == []


# ---- descriptions name only their own tool ----

OWN_WORDS = {            # the names only that tool's description may use
    "generate_images": ("generate_images", "Z-Image"),
    "rollout_alayaworld": ("rollout_alayaworld", "AlayaWorld"),
    "rollout_wan22": ("rollout_wan22", "Wan"),
    "rollout_ltx25": ("rollout_ltx25", "LTX"),
    "rollout_h3": ("rollout_h3", "MiniMax", "H3"),
}


def test_no_tool_description_names_another_generator_or_optional_tool(tmp_path):
    import re
    from ar_kernel.tools.captioner import register_caption_tool
    from ar_kernel.tools.gpu_jobs import build_gpu_backends
    reg = TokenRegistry()
    q = JobQueue(tmp_path / "run", threading.Lock(), wait_cap_s=60)
    try:
        for b in build_gpu_backends(toggled_cfg(), tmp_path / "run", [0, 1, 2, 3], reg):
            q.register(b)
        kit, mcp = ToolKit(reg, tmp_path / "run"), new_mcp(reg)
        register_gpu_tools(mcp, kit, q)
        register_caption_tool(mcp, kit, q)
        tools = {t.name: t.description for t in asyncio.run(mcp.list_tools())}
    finally:
        q.shutdown()
    assert set(OWN_WORDS) <= set(tools)
    named = [(tool, word) for tool, text in tools.items() for owner, words in OWN_WORDS.items() if owner != tool
             for word in words if re.search(rf"\b{re.escape(word)}\b", text)]
    assert named == []


def test_a_frame_image_with_an_exif_orientation_is_refused(tmp_path):
    """Some models apply the tag and some ignore it, so a rotated image would be cropped or stretched."""
    from PIL import Image
    from ar_kernel.tools.gpu_jobs import check_frame_image
    img = Image.new("RGB", (64, 36), (1, 2, 3))
    exif = img.getexif()
    exif[0x0112] = 6
    img.save(tmp_path / "turned.jpg", exif=exif)
    img.save(tmp_path / "plain.jpg")
    check_frame_image(KernelConfig.load(), tmp_path / "plain.jpg", (64, 36), "image")
    with pytest.raises(ToolError, match="image carries an EXIF orientation"):
        check_frame_image(KernelConfig.load(), tmp_path / "turned.jpg", (64, 36), "image")


def test_a_bridge_job_records_its_lock_wait_bridge_process_and_one_span_per_item(env):
    from ar_kernel import telemetry
    from ar_kernel.telemetry import tree
    from conftest import telemetry_payload, telemetry_records
    q, caller, ws, staging, run = env
    telemetry.open(run)
    telemetry.start("ar.run")
    items = [{"src": "a.mp4", "prompt": "p0", "seed": 0}, {"src": "a.mp4", "prompt": "p1", "seed": 1, "fail": True}]
    out = q.wait(caller, submit(q, caller, items)["job_id"], 120)
    assert out["state"] == "done", out
    records = telemetry_records(run)
    [job] = [r for r in records if r["kind"] == "start" and r["name"] == "job.rollout_fake"]
    under = [r["name"] for r in records if r["kind"] == "start" and r["parent"] == job["span"]]
    assert {"job.gpu_lock", "process", "job.item"} <= set(under) and under.count("job.item") == 2
    ends = {r["span"]: r for r in records if r["kind"] == "end"}
    item_spans = [r for r in records if r["kind"] == "start" and r["name"] == "job.item"]
    statuses = sorted(ends[r["span"]]["status"] for r in item_spans)
    assert statuses == ["error", "ok"]
    [failed] = [ends[r["span"]] for r in item_spans if ends[r["span"]]["status"] == "error"]
    assert telemetry_payload(run, failed["output"])["message"]["error"]          # the bridge's whole error
    handed = [r for r in records if r["kind"] == "start" and r["name"] == "file.kept"
              and telemetry_payload(run, r["inputs"])["how"] == "handed"]
    assert any(telemetry_payload(run, h["inputs"])["path"].endswith("/0.mp4") for h in handed)
    assert ends[job["span"]]["status"] == "ok"
    assert tree.check(tree.load(run)) == []


def test_gpu_memory_not_given_back_after_a_job_is_an_alert(tmp_path):
    import copy
    from ar_kernel import telemetry
    from ar_kernel.telemetry import tree
    from conftest import telemetry_records
    raw = copy.deepcopy(KernelConfig.load().raw)
    raw.setdefault("captioner", {})["memory_release_timeout_s"] = 0
    cfg = KernelConfig(raw=raw, repo_root=KernelConfig.load().repo_root)
    used = [100]

    class Holding(FakeJob):
        def finish(self, job, item, outputs, info, out):
            used[0] = 9000                                    # the worker left memory behind
            return super().finish(job, item, outputs, info, out)
    reg, run = TokenRegistry(), tmp_path / "run"
    q = JobQueue(run, threading.Lock(), wait_cap_s=120)
    ws, staging = tmp_path / "ws", tmp_path / "staging"
    ws.mkdir(); staging.mkdir()
    make_mp4(ws / "a.mp4", seconds=1, fps=24, width=736, height=414)
    q.register(Holding(cfg, run, [0], reg, gpu_memory=lambda g: {i: used[0] for i in g}))
    caller = reg.issue(node="n1", phase="improve_recipe", attempt=1, workspace_host=ws, staging_host=staging)
    telemetry.open(run)
    telemetry.start("ar.run")
    try:
        out = q.wait(caller, submit(q, caller, [{"src": "a.mp4", "prompt": "p", "seed": 0}])["job_id"], 120)
    finally:
        q.shutdown()
    assert job_result(out)["gpu_memory_released"] is False
    [alert] = [r for r in telemetry_records(run) if r["kind"] == "alert"]
    assert alert["name"] == "job.gpu_memory_held" and alert["details"]["after"] == {"0": 9000}
    assert tree.check(tree.load(run)) == []


def test_a_job_repeating_a_recent_one_of_the_same_tool_gets_a_note(env):
    q, caller, ws, staging, run = env
    args = {"items": [{"prompt": "a quiet beach", "seed": 1}]}
    first = q.submitted(caller, "rollout_fake", args)
    second = q.submitted(caller, "rollout_fake", args)
    assert set(first) == {"job_id"}
    assert second["note"].startswith("This is job 2 of rollout_fake in the last 10 minutes.")
    for job in q._jobs.values():
        job.created -= 600
    assert set(q.submitted(caller, "rollout_fake", args)) == {"job_id"}
