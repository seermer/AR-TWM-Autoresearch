"""batched_ask: the checks at submit, the downscaled images, and the job against a fake model server
(tests/fixtures/fake_vllm.py, no GPU)."""
import asyncio
import io
import json
import threading
from pathlib import Path

import pytest
from PIL import Image

from conftest import job_folder, job_result
from ar_kernel.config import KernelConfig
from ar_kernel.contract.verify import _MockBatchedAsk
from ar_kernel.tools import batched_ask as ba
from ar_kernel.tools.context import TokenRegistry
from ar_kernel.tools.jobs import JobQueue
from ar_kernel.tools.server import ToolError, ToolKit, new_mcp

FAKE = Path(__file__).parent / "fixtures" / "fake_vllm.py"
REAL = KernelConfig.load()


def fake_cfg(**over) -> KernelConfig:
    c = {**REAL.get("captioner"), "env": "autoresearcher", "memory_release_timeout_s": 2}
    return KernelConfig(raw={"captioner": c, "batched_ask": {**REAL.get("batched_ask"), **over}},
                        repo_root=REAL.repo_root)


class FakeServer(ba.BatchedAskBackend):
    """The real command line, with `vllm serve` swapped for the fake server."""
    def server_command(self, port, media_dir):
        return ["python", str(FAKE), *super().server_command(port, media_dir)[2:]]


@pytest.fixture
def env(tmp_path):
    reg = TokenRegistry()
    q = JobQueue(tmp_path / "run", threading.Lock(), wait_cap_s=120)
    q.register(FakeServer(fake_cfg(max_queries=4, max_images_per_query=2), tmp_path / "run", [0, 1, 2, 3], reg,
                          gpu_memory=lambda gpus: {g: 100 for g in gpus}))
    ws, staging = tmp_path / "ws", tmp_path / "staging"
    ws.mkdir(); staging.mkdir()
    Image.new("RGB", (3000, 1500), (200, 30, 30)).save(ws / "big.png")
    (ws / "notes.txt").write_text("not an image")
    caller = reg.issue(node="n1", phase="improve_recipe", attempt=1, workspace_host=ws, staging_host=staging)
    yield q, caller, tmp_path / "run"
    q.shutdown()


def test_answers_come_back_in_the_order_given_and_a_failed_query_leaves_the_others(env):
    q, caller, run = env
    queries = [{"question": "What is 2+2?"}, {"question": "EMPTY"},
               {"question": "What is this?", "images": ["big.png", "/workspace/big.png"]}]
    out = q.wait(caller, ba.submit(q, caller, queries)["job_id"], 120)
    assert out["state"] == "done", out
    assert job_result(out)["answers"] == [{"answer": "What is 2+2? [0 images]"}, {"error": "empty answer"},
                                          {"answer": "What is this? [2 images]"}]
    assert out["summary"] == {"items": 3, "failed": 1, "errors": [{"item": 1, "error": "empty answer"}]}
    folder = job_folder(run, out["id"])
    kept = [json.loads(line) for line in (folder / "messages.jsonl").read_text().splitlines()]
    assert all(m["info"]["reasoning"] == "thought about it" for m in kept if m["type"] == "item")   # kept, not returned
    argv = json.loads((folder / "fake_vllm.argv.json").read_text())
    assert json.loads(argv[argv.index("--limit-mm-per-prompt") + 1]) == {"image": 2, "video": 0}
    assert not (folder / "media").exists()


def test_an_answer_given_before_in_the_run_comes_from_the_cache_and_an_error_is_asked_again(env):
    q, caller, run = env
    Image.new("RGB", (64, 64), (0, 0, 200)).save(caller.workspace_host / "blue.png")
    first = [{"question": "What is 2+2?"}, {"question": "EMPTY"}, {"question": "What is this?", "images": ["big.png"]}]
    q.wait(caller, ba.submit(q, caller, first)["job_id"], 120)
    again = [*first, {"question": "What is this?", "images": ["blue.png"]}]
    out = q.wait(caller, ba.submit(q, caller, again)["job_id"], 120)
    assert job_result(out)["answers"] == [{"answer": "What is 2+2? [0 images]"}, {"error": "empty answer"},
                                          {"answer": "What is this? [1 images]"}, {"answer": "What is this? [1 images]"}]
    kept = (job_folder(run, out["id"]) / "messages.jsonl").read_text().splitlines()
    assert sorted(json.loads(m)["index"] for m in kept if json.loads(m)["type"] == "item") == [1, 3]


def test_an_image_gone_before_the_job_runs_is_that_querys_error(env):
    q, caller, _ = env
    with q.gpu_lock:
        job = ba.submit(q, caller, [{"question": "What is this?", "images": ["big.png"]}, {"question": "And 2+2?"}])["job_id"]
        (caller.workspace_host / "big.png").unlink()
    answers = job_result(q.wait(caller, job, 120))["answers"]
    assert answers[0]["error"].startswith("input:") and answers[1] == {"answer": "And 2+2? [0 images]"}


def test_an_image_is_sent_as_a_jpeg_no_larger_than_the_configured_side(env):
    _, caller, _ = env
    assert Image.open(io.BytesIO(ba.downscaled(caller, "big.png", 512))).size == (512, 256)


@pytest.mark.parametrize("queries, message", [
    ([], "queries is empty"),
    ([{"question": "x"}] * 5, "at most 4 queries per job: got 5"),
    (["x"], "a query is"),
    ([{"question": "x", "video": "a.mp4"}], "a query is"),
    ([{"question": " "}], "question is empty"),
    ([{"question": "x", "images": "big.png"}], "images must be a list of paths"),
    ([{"question": "x", "images": ["big.png"] * 3}], "at most 2 images per query: got 3"),
    ([{"question": "x", "images": ["/etc/passwd"]}], "outside /workspace"),
    ([{"question": "x", "images": ["missing.png"]}], "is not a file"),
    ([{"question": "x", "images": ["notes.txt"]}], "cannot be read as an image"),
])
def test_bad_queries_are_refused_before_a_job_is_queued(env, queries, message):
    q, caller, _ = env
    with pytest.raises(ToolError, match=message):
        ba.submit(q, caller, queries)


def test_queries_can_come_from_a_json_file(env):
    q, caller, _ = env
    (caller.workspace_host / "queries.json").write_text(json.dumps([{"question": "What is 2+2?"}]))
    out = q.wait(caller, ba.submit(q, caller, "queries.json")["job_id"], 120)
    assert job_result(out)["answers"] == [{"answer": "What is 2+2? [0 images]"}]


def _description(q) -> str:
    reg = TokenRegistry()
    mcp = new_mcp(reg)
    ba.register_batched_ask_tool(mcp, ToolKit(reg, q.run_dir), q)
    return {t.name: t for t in asyncio.run(mcp.list_tools())}["batched_ask"].description


def test_the_description_carries_the_configured_limits(env, tmp_path):
    text = _description(env[0])
    assert "at most 2 image files under /workspace per query" in text and "At most 4 queries per job." in text
    assert f"at most {REAL.get('batched_ask.max_image_side')} px" in text


def test_the_contract_checks_mock_answers_every_query_without_a_server(tmp_path):
    q = JobQueue(tmp_path / "run", threading.Lock(), wait_cap_s=5)
    q.register(_MockBatchedAsk(REAL))
    (tmp_path / "ws").mkdir(); (tmp_path / "st").mkdir()
    caller = TokenRegistry().issue(node="n1", phase="contract", attempt=1, workspace_host=tmp_path / "ws",
                                   staging_host=tmp_path / "st")
    try:
        out = q.wait(caller, ba.submit(q, caller, [{"question": "a"}, {"question": "b"}])["job_id"], 5)
        assert f"At most {REAL.get('batched_ask')['max_queries']} queries per job." in _description(q)
    finally:
        q.shutdown()
    assert job_result(out)["answers"] == [{"answer": "mock answer"}] * 2
