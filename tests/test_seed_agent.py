"""The seed agent: pure helpers in-process, then both entry points run the way a
container runs them (python -m ar_contract.run in a subprocess) against the kernel's
real gateway (scripted mock mode) and the mock tool server, over Unix sockets."""
from conftest import client_dir, git_file
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

REPO = Path(__file__).resolve().parents[1]
SEED = REPO / "seed_agent"
sys.path.insert(0, str(SEED))


def asynced(fn):
    """`fn` as a coroutine function."""
    async def run(*args):
        return fn(*args)
    return run


def _data_lineage(depth):
    node = {"status": "scored", "score": 0.7, "error": None, "recipe": {"optimizer.lr": 1e-4},
            "data": {"d": {"clips": 8, "weight": 1.0,
                           "sources": {"hf:org/walks": 8}}},
            "rationale": "why", "summary": "more turning clips",
            "metrics": {"frame_aesthetics": 0.6},
            "aggregates": {"dimensions": {"quality": 0.7}, "metrics": {"frame_aesthetics": 0.6},
                           "groups": {"category": {"Urban": {"quality": 0.7}},
                                      "viewpoint": {"first_person": {"quality": 0.7}}}}}
    return [{**node, "node_id": "root", "score": 0.6, "data": {}, "recipe": None, "rationale": None, "summary": None},
            *[{**node, "node_id": f"n{i}"} for i in range(1, depth)]]


def _edit_lineage(depth):
    process = {"phases": [{"phase": "improve_recipe", "attempt": 1, "snapshots": ["s1", "s2"], "accepted": "s2",
                           "conversations": [{"role": "recipe_planner", "turns": 12,
                                              "transcript": "transcripts/improve_recipe-1/01-recipe_planner.jsonl"}]}],
               "tools": {"data_ingest": {"calls": 9, "errors": 4}}, "tool_errors": [],
               "gpu_jobs": {"run": 2, "failed": 1},
               "ingest": {"accepted": 5, "rejected": 4, "reasons": [{"reason": "moving clips need poses", "count": 4}]},
               "gates": {},
               "attempts": [{"phase": "edit_self", "attempt": 1, "outcome": "failed"},
                            {"phase": "edit_self", "attempt": 2, "outcome": "passed"},
                            {"phase": "improve_recipe", "attempt": 1, "outcome": "continued"},
                            {"phase": "improve_recipe", "attempt": 2, "outcome": "passed"}]}
    node = {"status": "scored", "error": None, "edit": {"snapshot_id": "a" * 40, "summary": "Added a pose check tool."},
            "code_diff_stats": [{"path": "agent/tools.py", "added": 30, "removed": 2}], "process": process}
    return [{"node_id": "root", "status": "scored", "error": None, "edit": None, "code_diff_stats": [],
             "process": {"attempts": []}},
            *[{**node, "node_id": f"n{i}"} for i in range(1, depth)]]


GUIDE = {"cause_and_effect": {"dimension": "physics", "weight": 4.5, "measures": "physics holds"}}


def _recipe_ctx(**over):
    from ar_contract.models import RecipeContext
    return RecipeContext(**{**dict(
        n_gpus=4, metric_guide=GUIDE,
        tunable_rules={"optimizer.lr": {"type": "float", "min": 0, "min_exclusive": True}},
        recipe_guide={"optimizer.lr": {"base": 1e-4, "meaning": "peak rate"}},
        lora_allowlist=[[64, 64]]), **over})


# ---- contexts ----

def test_the_data_digest_has_scores_the_metric_guide_and_the_recent_lineage():
    from agent.briefing import LINEAGE_SHOWN, recipe_planner_context
    ctx = _recipe_ctx(lineage=_data_lineage(100), siblings=_data_lineage(3)[1:], tools=["data_query"])
    text = recipe_planner_context(ctx, "/workspace/scratch/recipe_planner-1")
    assert text.index("## Recipe") < text.index("## Metrics") < text.index("## Siblings") < text.index("## Lineage")
    assert "## Retry" not in text and "Kernel tools" not in text and "data_query" not in text
    assert "| optimizer.lr | float | > 0 |" in text
    assert "| key | type | lower bound | base | parent | meaning |" in text
    assert "| cause_and_effect | physics | 4.5 | physics holds |" in text
    assert "|  | root | n90 | n91 |" in text                    # score tables: the root, then the last 10
    assert "| viewpoint: first_person / quality | 0.7 |" in text and "Urban" not in text
    assert text.count("\n### n") == LINEAGE_SHOWN + 2 and "### n99: scored, score 0.7" in text and "### n89:" not in text
    assert "- Summary: more turning clips" in text and "hf:org/walks x8" in text and "Hypothesis" not in text
    assert "Data formats" not in text and len(text) < 40_000


def test_a_node_that_failed_before_scoring_still_renders_in_the_data_digest():
    from agent.briefing import recipe_planner_context
    failed = {"node_id": "n1", "status": "train_failed", "score": None, "error": "loss became nan",
              "metrics": {}, "aggregates": None, "data": {}, "recipe": None, "rationale": None, "summary": None}
    text = recipe_planner_context(_recipe_ctx(lineage=[_data_lineage(1)[0], failed]), "/s")
    assert "### n1: train_failed, score -" in text and "- Error: loss became nan" in text


def test_the_edit_digest_shows_how_runs_went_and_no_score():
    from ar_contract.models import EditContext
    from agent.briefing import edit_planner_context
    ctx = EditContext(lineage=_edit_lineage(3),
                      siblings=_edit_lineage(2)[1:],
                      archive={"nodes": [{"node_id": "root", "status": "scored"}, {"node_id": "n1", "status": "scored"},
                                         {"node_id": "n2", "status": "train_failed"}]})
    text = edit_planner_context(ctx, {"tools": "agent/tools.py -- the agent's tools"}, "/workspace/scratch/edit_planner-1")
    assert ", score " not in text and "| score |" not in text and "0.7" not in text      # a status may say "scored"
    assert "### Scores" not in text and "### Metrics" not in text and " min" not in text
    assert "3 nodes: scored 2, train_failed 1" in text
    assert "  - tools: agent/tools.py -- the agent's tools" in text
    assert "- `/workspace/scratch/edit_planner-1`: your scratch folder" in text
    assert "- `/workspace/tool_output`: every tool call's full output" in text
    for line in ("### n2: scored", "- Summary: Added a pose check tool.", "- Code changed: agent/tools.py (+30/-2)",
                 "- improve_recipe attempt 1: recipe_planner 12 turns "
                 "(/nodes/n2/transcripts/improve_recipe-1/01-recipe_planner.jsonl); snapshots: s1, s2; result: s2",
                 "- Kernel tool calls (errors): data_ingest 9 (4)", "- GPU jobs: 2 run, 1 failed",
                 "- Ingest: 5 accepted, 4 rejected; 4x moving clips need poses",
                 "- Failed attempts: edit_self 1 failed\n", "- improve_recipe attempts that submitted their work for a later phase: 1\n"):
        assert line in text, line
    assert "rounds" not in text and "compactions" not in text and "Local tool" not in text


def test_the_data_roles_see_the_earlier_phases_and_only_the_planner_how_this_one_ends():
    from agent.briefing import (data_engineer_context, recipe_planner_context, recipe_reviewer_context,
                                researcher_context)
    earlier = [{"path": "/earlier/1", "summary": "built the walking set", "clips_ingested": 40, "snapshot_id": "e1",
                "snapshot": {"data_commit": "dc1", "recipe": {"optimizer.lr": 1e-5}, "rationale": "fits"}},
               {"path": "/earlier/2", "summary": "checked captions", "clips_ingested": 0, "snapshot_id": "e2",
                "snapshot": None}]
    ends = "- This phase ends when you call submit_result. With `train` false, you submit this phase's work"
    for build in (recipe_planner_context, data_engineer_context, recipe_reviewer_context, researcher_context):
        text = build(_recipe_ctx(new_clips_per_commit=100, earlier_phases=earlier, lineage=_data_lineage(2)), "/s")
        assert (ends in text) == (build is recipe_planner_context)
        assert "subphase" not in text.lower() and "Data commits:" not in text
        assert text.index("## This node") < text.index("## Earlier improve_recipe phases of this node") < text.index("## Folders")
        for line in ("### /earlier/1\n- Summary: built the walking set\n- Clips added: 40\n"
                     "- Snapshot e1: data commit dc1, recipe optimizer.lr 1e-05; rationale: fits",
                     "### /earlier/2\n- Summary: checked captions\n- Clips added: 0\n"
                     "- Snapshot e2: no data commit or recipe"):
            assert line in text, line
        assert ("## Lineage" in text) == (build in (recipe_planner_context, researcher_context))
    planner = recipe_planner_context(_recipe_ctx(), "/s")
    assert "or build on it. With `train` true" in planner
    for build in (recipe_planner_context, data_engineer_context, recipe_reviewer_context, researcher_context):
        assert ("- A data commit can hold any clips of kept data commits, from this node or any other, and at "
                "most 100 clips that no kept commit holds yet. Each later phase of this node can add up to 100 more "
                "this way.") in build(_recipe_ctx(new_clips_per_commit=100), "/s")
    assert "## Earlier improve_recipe phases" not in planner
    assert "kept with /workspace" in researcher_context(_recipe_ctx(), "/s")


def test_builders_and_reviewers_get_what_they_act_on_and_not_the_history():
    from ar_contract.models import EditContext
    from agent.briefing import coder_context, data_engineer_context, edit_reviewer_context, recipe_reviewer_context
    ctx = _recipe_ctx(lineage=_data_lineage(5),
                      target_skill={"name": "rain starting", "sentence": "rain begins to fall", "description": "d"})
    for build in (data_engineer_context, recipe_reviewer_context):
        text = build(ctx, "/workspace/scratch/x-3")
        assert "## Recipe" in text and "## Metrics" in text
        assert "## Lineage" not in text and "## Archive" not in text
        assert "## Target skill" in text and "- name: rain starting" in text and "- sentence: rain begins to fall" in text
        assert "`/workspace/scratch/x-3`: your scratch folder" in text
    assert "kept with /workspace" in data_engineer_context(ctx, "/s")
    assert "removed when your conversation ends" in recipe_reviewer_context(ctx, "/s")
    assert "## Target skill" not in data_engineer_context(_recipe_ctx(), "/s")
    assert "- Node id: n7\n" in data_engineer_context(_recipe_ctx(node_id="n7"), "/s")      # data_query's ingested_by
    edit = EditContext(folders={"/agent": "the agent code you change"})
    for build in (coder_context, edit_reviewer_context):
        text = build(edit, {"harness": "agent/harness.py"}, "/workspace/scratch/coder-2")
        assert "  - harness: agent/harness.py" in text and "## Retry" not in text and "Nodes left" not in text
        assert "## Folders\n\n- `/agent`: the agent code you change\n- `/workspace/tool_output`: " in text


def test_a_trained_node_with_an_empty_recipe_says_so():
    from agent.briefing import data_node
    node = {"node_id": "n1", "status": "scored", "score": 0.5, "rationale": None, "recipe": {},
            "data": {"d": {"weight": 1.0, "clips": 4, "sources": {"dataset:o/s": 4}}},
            "data_commit": "c1"}
    assert data_node(node).endswith("- Recipe: all values kept at their base values")
    assert "Recipe" not in data_node({**node, "data": {}})                    # the root trained nothing
    baseline = "- The root is the baseline: the model with no further fine-tuning."
    assert baseline in data_node({**node, "node_id": "root", "data": {}}) and baseline not in data_node(node)


def test_brief_marks_a_cut_and_points_to_the_full_context(monkeypatch):
    from agent import orchestration
    monkeypatch.setattr(orchestration, "BRIEF_CHARS", 20)
    out = orchestration.brief("x" * 100)
    assert out.startswith("<context>") and out.endswith("/context/context.json]\n</context>")


# ---- roles and the delegate tool, in-process ----

class FakeModel:
    """chat_model's stand-in: replies from `replies[role]` in order, and records each request."""
    def __init__(self, replies: dict, seen: list, role: str) -> None:
        self.replies, self.seen, self.role = replies, seen, role

    def bind_tools(self, tools, **kw):
        return self

    def bind(self, **kw):
        return self

    async def ainvoke(self, messages):
        from langchain_core.messages import AIMessage
        self.seen.append((self.role, list(messages)))
        if isinstance(self.replies[self.role][0], Exception):
            raise self.replies[self.role].pop(0)
        reply = self.replies[self.role].pop(0)
        if isinstance(reply, AIMessage):
            return reply
        text, calls = reply
        return AIMessage(content=text, tool_calls=[{"name": n, "args": a, "id": f"c{uuid.uuid4().hex[:6]}",
                                                    "type": "tool_call"} for n, a in calls])


@pytest.fixture
def orch(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_TOKEN", "t")
    monkeypatch.setenv("AR_WORKSPACE", str(tmp_path / "ws"))
    from agent import orchestration
    monkeypatch.setattr(orchestration, "SCRATCH", tmp_path / "ws" / "scratch")
    replies, seen = {}, []
    monkeypatch.setattr(orchestration, "chat_model", lambda model, role: FakeModel(replies, seen, role))
    return orchestration, replies, seen


class Schema:
    from pydantic import BaseModel

    class Report(BaseModel):
        """Hand back."""
        report: str


def test_a_role_keeps_its_conversation_and_scratch_until_closed(orch):
    o, replies, seen = orch
    replies["coder"] = [("", [("submit_coder", {"report": "one"})]), ("", [("submit_coder", {"report": "two"})])]
    role = o.Role("coder", lambda scratch: f"CONTEXT {scratch}", [], "submit_coder", Schema.Report)
    assert asyncio.run(role.run("first")) == {"report": "one"}
    assert role.scratch.is_dir() and role.scratch.name.startswith("coder-")
    assert asyncio.run(role.run("second")) == {"report": "two"}
    first, second = (messages for _, messages in seen)
    assert first[0].content == role.system and first[1].content == f"<context>\nCONTEXT {role.scratch}\n</context>\n\nfirst"
    assert [m.content for m in second[1:] if m.type == "human"][-1] == "second" and len(second) == 5
    role.close()
    assert not role.scratch.exists()


def test_a_role_whose_call_raises_keeps_the_work_before_it(orch):
    o, replies, seen = orch
    replies["coder"] = [("", [("write_file", {"path": "a.txt", "content": "x"})]), RuntimeError("gateway gave up"),
                        ("", [("submit_coder", {"report": "two"})])]
    role = o.Role("coder", lambda scratch: "C", [], "submit_coder", Schema.Report)
    with pytest.raises(RuntimeError, match="gateway gave up"):
        asyncio.run(role.run("first"))
    asyncio.run(role.run("second"))
    assert [m.type for m in seen[-1][1]] == ["system", "human", "ai", "tool", "human"]
    assert seen[-1][1][3].content.startswith("wrote 1 chars to ") and seen[-1][1][4].content == "second"


def test_a_role_that_never_submits_is_reminded_four_times_then_raises(orch):
    o, replies, seen = orch
    replies["coder"] = [("I am done", [])] * 5
    role = o.Role("coder", lambda scratch: "C", [], "submit_coder", Schema.Report)
    with pytest.raises(o.NoSubmission, match="coder ended its turn without calling submit_coder, after 4 reminders"):
        asyncio.run(role.run("task"))
    assert [m.content for m in seen[-1][1] if m.type == "human"][1:] == [o.REMIND.format(tool="submit_coder")] * 4


def test_a_reply_cut_off_at_the_output_limit_is_reminded_of_that(orch):
    from langchain_core.messages import AIMessage
    o, replies, seen = orch
    replies["coder"] = [AIMessage(content="", response_metadata={"finish_reason": "length"}), ("I am done", []),
                        ("", [("submit_coder", {"report": "r"})])]
    role = o.Role("coder", lambda scratch: "C", [], "submit_coder", Schema.Report)
    assert asyncio.run(role.run("task")) == {"report": "r"}
    assert [m.content for m in seen[-1][1] if m.type == "human"][1:] == [
        "Your last message was cut off at the output limit.", o.REMIND.format(tool="submit_coder")]


def test_replies_cut_off_in_their_calls_use_up_the_reminders(orch):
    from langchain_core.messages import AIMessage
    o, replies, seen = orch
    cut = AIMessage(content="", response_metadata={"finish_reason": "length"},
                    tool_calls=[{"name": "submit_coder", "args": {}, "id": "c1", "type": "tool_call"}])
    replies["coder"] = [cut] * 5
    role = o.Role("coder", lambda scratch: "C", [], "submit_coder", Schema.Report)
    with pytest.raises(o.NoSubmission, match="after 4 reminders"):
        asyncio.run(role.run("task"))
    assert [m.content for m in seen[-1][1] if m.type == "human"][1:] == [o.REMIND_CUT] * 4
    assert role.value is None                       # the cut-off submit never ran


def test_a_check_refuses_a_submission_or_adds_to_it(orch):
    from langchain_core.tools import ToolException
    o, replies, seen = orch

    async def check(value):
        if value["report"] == "bad":
            raise ToolException("not yet")
        return {"snapshot_id": "s1"}
    replies["coder"] = [("", [("submit_coder", {"report": "bad"})]), ("", [("submit_coder", {"report": "good"})])]
    role = o.Role("coder", lambda scratch: "C", [], "submit_coder", Schema.Report, check)
    assert asyncio.run(role.run("task")) == {"report": "good", "snapshot_id": "s1"}
    assert seen[-1][1][-1].content == "Error: not yet"


class FakeRole:
    def __init__(self, results, log, name="coder"):
        self.results, self.log, self.name, self.closed = results, log, name, False
        self.tools, self.submit, self.compact_on_delegation, self.messages = [], f"submit_{name}", False, []

    async def run(self, briefing):
        self.log.append((self.name, briefing))
        self.messages.append(briefing)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def handoff(self):
        pass

    def close(self):
        self.closed = True


def test_a_build_hands_back_and_a_review_is_a_separate_call_on_a_snapshot_handed_back(orch):
    o = orch[0]
    from agent.entry import MAX_ROUNDS
    from langchain_core.tools import ToolException
    log, reviewers, handbacks = [], [], []
    builder = FakeRole([{"report": f"r{i}", "snapshot_id": f"s{i}"} for i in range(MAX_ROUNDS)], log)

    def reviewer():
        reviewers.append(FakeRole([{"verdict": "falls_short", "findings": "f"}], log, "edit_reviewer"))
        return reviewers[-1]
    caller = lambda: FakeRole([], [])
    build = o.agent_tool("coder", o.EditPlan, o.build(builder, handbacks), caller=caller)
    review = o.agent_tool("edit_reviewer", o.ReviewRequest,
                          o.review(reviewer, o.handed_back(handbacks), asynced(lambda h: f"REVIEW {h['snapshot_id']} {h['plan'][:6]}")), caller=caller,
                          check=o.handed_back(handbacks))
    plan = dict(problem="p", evidence="e", mechanism="m", check="c")
    assert json.loads(asyncio.run(build.ainvoke(plan))) == {"snapshot_id": "s0", "report": "r0"}
    assert log[0][1].startswith("<plan>\n") and reviewers == []                 # no review unless the planner asks
    with pytest.raises(ToolException, match=r"^s9 is not a snapshot handed back in this conversation\. The ones you "
                                            r"can have reviewed: s0\.$"):
        asyncio.run(review.ainvoke({"snapshot_id": "s9"}))
    asyncio.run(build.ainvoke(plan))
    assert log[1][1].startswith("The planner revised the plan.\n\n<plan>")
    out = json.loads(asyncio.run(review.ainvoke({"snapshot_id": "s0", "focus": "the prompts"})))  # not the latest
    assert out == {"verdict": "falls_short", "findings": "f"}
    assert log[2] == ("edit_reviewer", "REVIEW s0 <plan>\n\n<focus>\nthe prompts\n</focus>") and reviewers[0].closed
    asyncio.run(review.ainvoke({"snapshot_id": "s1"}))
    assert log[3] == ("edit_reviewer", "REVIEW s1 <earli") and len(reviewers) == 2     # a new reviewer, no focus
    assert "earlier_plan" not in handbacks[0]["plan"]
    first, current = handbacks[1]["plan"].split("\n\n")
    assert first.startswith("<earlier_plan>\n") and first.endswith("\n</earlier_plan>")
    assert current.startswith("<plan>\n") and current.endswith("\n</plan>")
    assert build.metadata == {"ends_batch": True} and build.name == "coder" and build.description == o.EditPlan.__doc__
    for _ in range(MAX_ROUNDS - 2):
        asyncio.run(build.ainvoke(plan))
    with pytest.raises(ToolException, match=f"No calls left: coder was called {MAX_ROUNDS} times"):
        asyncio.run(build.ainvoke(plan))
    for _ in range(MAX_ROUNDS - 2):           # each tool has its own calls, and the refused one did not count
        asyncio.run(review.ainvoke({"snapshot_id": "s3"}))
    with pytest.raises(ToolException, match=f"No calls left: edit_reviewer was called {MAX_ROUNDS} times"):
        asyncio.run(review.ainvoke({"snapshot_id": "s3"}))
    assert [h["snapshot_id"] for h in handbacks] == [f"s{i}" for i in range(MAX_ROUNDS)]


def test_the_researcher_keeps_its_conversation_across_questions(orch):
    o, replies, seen = orch
    replies["researcher"] = [("", [("submit_research", {"findings": "f1", "evidence": "e1"})]), ("SUMMARY", []),
                             ("", [("submit_research", {"findings": "f2", "evidence": "e2", "open": "o"})]),
                             ("SUMMARY 2", [])]
    researcher = o.Role("researcher", lambda scratch: "C", [], "submit_research", o.Research, compact_on_delegation=True)
    tool = o.agent_tool("researcher", o.Question, o.research(researcher), caller=lambda: FakeRole([], []))
    assert json.loads(asyncio.run(tool.ainvoke({"question": "why flat?"}))) == {"findings": "f1", "evidence": "e1", "open": ""}
    assert json.loads(asyncio.run(tool.ainvoke({"question": "and the loss?"})))["open"] == "o"
    second = seen[2][1]                                        # the summary of the first question, then the second
    assert [m.type for m in second] == ["system", "human", "human"] and "SUMMARY" in second[1].content
    assert second[2].content == "and the loss?"
    researcher.close()


def test_a_builder_that_fails_reaches_the_planner_as_an_error_and_uses_a_call(orch):
    o = orch[0]
    from agent.harness import run_tool
    builder = FakeRole([o.NoSubmission("coder ended its turn without calling submit_coder, after 4 reminders"),
                        {"report": "r", "snapshot_id": "s"}], [])
    handbacks = []
    tool = o.agent_tool("coder", o.EditPlan, o.build(builder, handbacks), caller=lambda: FakeRole([], []))
    call = {"name": "coder", "args": dict(problem="p", evidence="e", mechanism="m", check="c"), "id": "c1"}
    message = asyncio.run(run_tool({"coder": tool}, call, "edit_planner", None))
    assert message.status == "error" and message.content == (
        "Error: NoSubmission: coder ended its turn without calling submit_coder, after 4 reminders")
    assert handbacks == []
    asyncio.run(run_tool({"coder": tool}, call, "edit_planner", None))
    assert [h["snapshot_id"] for h in handbacks] == ["s"]


def test_a_builder_with_compaction_on_delegation_compacts_after_it_submits(orch):
    o, replies, seen = orch
    from agent.harness import CONTINUATION
    replies["coder"] = [("", [("submit_coder", {"report": "one"})]), ("SUMMARY", []),
                        ("", [("submit_coder", {"report": "two"})]), ("SUMMARY 2", [])]

    async def check(value):
        return {"snapshot_id": "s"}
    builder = o.Role("coder", lambda scratch: "C", [], "submit_coder", Schema.Report, check,
                     compact_on_delegation=True)
    tool = o.agent_tool("coder", o.EditPlan, o.build(builder, []), caller=lambda: FakeRole([], []))
    plan = dict(problem="p", evidence="e", mechanism="m", check="c")
    asyncio.run(tool.ainvoke(plan))
    assert [m.type for m in builder.messages] == ["human"] and builder.messages[0].content == (
        f"{builder.pinned}\n\n{CONTINUATION.format(summary='SUMMARY')}")
    asyncio.run(tool.ainvoke(plan))
    assert [m.type for m in seen[2][1]] == ["system", "human", "human"]
    assert seen[2][1][2].content.startswith("The planner revised the plan.")
    builder.close()


def test_seed_flag_defaults_and_reviewers_may_enable_delegation_compaction(orch, monkeypatch):
    o = orch[0]
    built = {}
    real = o.Role.__init__

    def record(self, name, *a, **k):
        real(self, name, *a, **k)
        built[name] = self.compact_on_delegation
    monkeypatch.setattr(o.Role, "__init__", record)
    o.check_roles()
    assert built == {"data_engineer": True, "researcher": True, "coder": True, "recipe_planner": False,
                     "edit_planner": False, "recipe_reviewer": False, "edit_reviewer": False}

    def reviewer_too(self, name, *a, **k):
        record(self, name, *a, **{**k, "compact_on_delegation": name.endswith("reviewer") or
                                  k.get("compact_on_delegation", False)})
    monkeypatch.setattr(o.Role, "__init__", reviewer_too)
    o.check_roles()
    assert built["recipe_reviewer"] and built["edit_reviewer"]



@pytest.mark.parametrize("flags", [(a, b, c) for a in (False, True) for b in (False, True) for c in (False, True)])
@pytest.mark.parametrize("rounds", [1, 2])
def test_every_handoff_honors_the_outgoing_role_flag(orch, flags, rounds):
    o, replies, seen = orch
    planner_flag, builder_flag, reviewer_flag = flags
    plan = dict(problem="p", evidence="e", mechanism="m", check="c")
    replies["edit_planner"], replies["coder"], replies["edit_reviewer"] = [], [], []
    for i in range(rounds):
        replies["edit_planner"].append(("plan", [("future_builder", plan)]))
        if planner_flag:
            replies["edit_planner"].append(("PLANNER SUMMARY", []))
        replies["coder"].append(("", [("submit_coder", {"report": f"built {i}"})]))
        if builder_flag:
            replies["coder"].append(("BUILDER SUMMARY", []))
        replies["edit_planner"].append(("", [("edit_reviewer", {"snapshot_id": "s"})]))
        if planner_flag:
            replies["edit_planner"].append(("PLANNER SUMMARY", []))
        replies["edit_reviewer"].append(("", [("submit_review", {"verdict": "carries_out_plan", "findings": "checked"})]))
        if reviewer_flag:
            replies["edit_reviewer"].append(("REVIEW SUMMARY", []))
    replies["edit_planner"].append(("", [("finish", {"report": "done"})]))
    async def built(value):
        return {"snapshot_id": "s"}
    builder = o.Role("coder", lambda s: "builder context", [], "submit_coder", Schema.Report, built,
                     compact_on_delegation=builder_flag)
    reviews = []
    def reviewer():
        role = o.Role("edit_reviewer", lambda s: "review context", [], "submit_review", o.Review,
                      compact_on_delegation=reviewer_flag)
        reviews.append(role)
        return role
    handbacks = []
    caller = lambda: planner
    tools = [o.agent_tool("future_builder", o.EditPlan, o.build(builder, handbacks), caller=caller),
             o.agent_tool("edit_reviewer", o.ReviewRequest, o.review(reviewer, o.handed_back(handbacks), asynced(lambda h: "review")), caller=caller)]
    planner = o.Role("edit_planner", lambda s: "planner context", tools, "finish", Schema.Report,
                     compact_on_delegation=planner_flag)
    assert asyncio.run(planner.run("work")) == {"report": "done"}
    assert len(handbacks) == rounds and len(reviews) == rounds
    expected = []
    for _ in range(rounds):
        expected += ["edit_planner"] * (1 + planner_flag)
        expected += ["coder"] * (1 + builder_flag)
        expected += ["edit_planner"] * (1 + planner_flag)
        expected += ["edit_reviewer"] * (1 + reviewer_flag)
    assert [name for name, _ in seen] == [*expected, "edit_planner"]
    assert all(not role.scratch.exists() for role in reviews)
    assert sum("PLANNER SUMMARY" in m.text for m in planner.messages) == int(planner_flag)
    for role in (planner, builder):
        role.close()


@pytest.mark.parametrize("failure_role", ["edit_planner", "coder", "edit_reviewer"])
def test_compaction_failure_is_a_tool_error_and_prevents_the_next_handoff(orch, failure_role):
    o, replies, seen = orch
    plan = dict(problem="p", evidence="e", mechanism="m", check="c")
    reviewed = failure_role == "edit_reviewer"
    replies.update({"edit_planner": [("", [("coder", plan)])],
                    "coder": [("", [("submit_coder", {"report": "built"})])],
                    "edit_reviewer": [("", [("submit_review", {"verdict": "falls_short", "findings": "f"})])]})
    if reviewed:
        replies["edit_planner"].append(("", [("edit_reviewer", {"snapshot_id": "s"})]))
    replies[failure_role].append(RuntimeError("provider unavailable"))
    replies["edit_planner"].append(("", [("finish", {"report": "recovered"})]))
    async def built(value):
        return {"snapshot_id": "s"}
    builder = o.Role("coder", lambda s: "C", [], "submit_coder", Schema.Report, built,
                     compact_on_delegation=failure_role == "coder")
    reviews = []
    def reviewer():
        role = o.Role("edit_reviewer", lambda s: "C", [], "submit_review", o.Review, compact_on_delegation=reviewed)
        reviews.append(role)
        return role
    handbacks = []
    caller = lambda: planner
    tools = [o.agent_tool("coder", o.EditPlan, o.build(builder, handbacks), caller=caller),
             o.agent_tool("edit_reviewer", o.ReviewRequest, o.review(reviewer, o.handed_back(handbacks), asynced(lambda h: "review")), caller=caller)]
    planner = o.Role("edit_planner", lambda s: "C", tools, "finish", Schema.Report,
                     compact_on_delegation=failure_role == "edit_planner")
    assert asyncio.run(planner.run("go"))["report"] == "recovered"
    assert len(handbacks) == reviewed                          # a builder whose handoff failed handed nothing back
    errors = [m for m in planner.messages if m.type == "tool" and m.status == "error"]
    assert len(errors) == 1 and errors[0].text == "Error: RuntimeError: provider unavailable"
    assert len([m for m in planner.messages if m.type == "tool"]) == 2 + reviewed
    assert bool(reviews) == reviewed
    assert bool(builder.messages) == (failure_role != "edit_planner")
    assert all(not role.scratch.exists() for role in reviews)
    planner.close(), builder.close()


def test_threshold_and_delegation_share_one_summary_and_mixed_batches_stay_valid(orch, monkeypatch):
    o, replies, seen = orch
    from langchain_core.tools import StructuredTool
    monkeypatch.setattr(o, "CONTEXT_WINDOW", 1000)
    original = FakeModel.ainvoke
    async def with_usage(self, messages):
        reply = await original(self, messages)
        if self.role == "edit_planner":
            reply.usage_metadata = {"input_tokens": 800, "output_tokens": 100, "total_tokens": 900}
        return reply
    monkeypatch.setattr(FakeModel, "ainvoke", with_usage)
    plan = dict(problem="p", evidence="e", mechanism="m", check="c")
    replies["edit_planner"] = [("whole batch", [("echo", {"text": "before"}), ("coder", plan),
                                                ("echo", {"text": "after"})]), ("SUMMARY", []), ("done", [])]
    builder = FakeRole([{"report": "built", "snapshot_id": "s"}], [])
    tool = o.agent_tool("coder", o.EditPlan, o.build(builder, []), caller=lambda: planner)
    ran = []
    async def echo(text: str) -> str:
        ran.append(text)
        return text
    echo_tool = StructuredTool.from_function(coroutine=echo, name="echo", description="Echo.")
    planner = o.Role("edit_planner", lambda s: "C", [echo_tool, tool], "finish", Schema.Report,
                     compact_on_delegation=True)
    planner.pinned = "PINNED"
    planner.messages.append(o.HumanMessage("go"))
    replies["edit_planner"][-1] = ("", [("finish", {"report": "done"})])
    replies["edit_planner"].append(("FINAL SUMMARY", []))
    assert asyncio.run(planner.run("go"))["report"] == "done"
    assert ran == ["before"]
    assert len(seen) == 4
    continuing = seen[2][1]
    batch = next(m for m in continuing if m.type == "ai")
    results = [m for m in continuing if m.type == "tool"]
    assert batch.text == "whole batch" and len(batch.tool_calls) == 3
    assert [m.tool_call_id for m in results] == [c["id"] for c in batch.tool_calls]
    assert results[0].text == "before" and results[2].text.startswith("Not run: coder ran")
    assert all("Not run yet" not in m.text for _, messages in seen for m in messages)
    planner.close()


def test_submit_result_accepts_only_a_handed_back_snapshot_and_lists_the_valid_ones(orch):
    o = orch[0]
    from langchain_core.tools import ToolException
    handbacks = [{"snapshot_id": "a", "data_commit": None}, {"snapshot_id": "b", "data_commit": "c"}, {"snapshot_id": "e"}]
    asyncio.run(o.result_check(handbacks)({"snapshot_id": "a"}))
    with pytest.raises(ToolException, match=r"^z is not a snapshot handed back in this conversation\. The ones you can "
                                            r"accept: a, b, e\.$"):
        asyncio.run(o.result_check(handbacks)({"snapshot_id": "z"}))
    ctx = NS(earlier_phases=[{"snapshot_id": "e1", "snapshot": {"data_commit": "c"}},
                             {"snapshot_id": "e2", "snapshot": None}])
    check = o.recipe_result_check(ctx, handbacks)
    asyncio.run(check({"snapshot_id": "a", "train": False}))                        # submits, even with no result
    asyncio.run(check({"snapshot_id": "e1", "train": True}))
    with pytest.raises(ToolException, match=r"^e1 is not a snapshot handed back in this phase\. The ones you can "
                                            r"submit: a, b, e\.$"):
        asyncio.run(check({"snapshot_id": "e1", "train": False}))
    with pytest.raises(ToolException, match=r"^b was handed back in this phase, so it cannot be trained yet\. Submit it "
                                            r"with train false, and a later phase can train it\. Training an earlier "
                                            r"snapshot instead drops this phase's work\.$"):
        asyncio.run(check({"snapshot_id": "b", "train": True}))
    with pytest.raises(ToolException, match=r"^e2 is not a snapshot an earlier phase submitted with a data "
                                            r"commit and a recipe\. The ones you can train: e1\.$"):
        asyncio.run(check({"snapshot_id": "e2", "train": True}))
    with pytest.raises(ToolException, match=r"^No earlier phase submitted a snapshot with a data commit and a recipe, "
                                            r"so this phase cannot train\. Submit this phase's work with train false\.$"):
        asyncio.run(o.recipe_result_check(NS(earlier_phases=ctx.earlier_phases[1:]), handbacks)(
            {"snapshot_id": "b", "train": True}))
    with pytest.raises(ToolException, match="none yet"):
        asyncio.run(o.recipe_result_check(ctx, [])({"snapshot_id": "a", "train": False}))
    from ar_contract.models import SUMMARY_CHARS
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        o.RecipeSubmit(snapshot_id="b", summary="x" * (SUMMARY_CHARS + 1))   # the contract's cap, checked here


class FakeSession:
    def __init__(self, recipe_ok=True):
        self.calls, self.recipe_ok = [], recipe_ok

    async def call_tool(self, name, args):
        self.calls.append((name, args))
        result = {"snapshot": {"snapshot_id": f"s{len(self.calls)}"},
                  "recipe_check": {"ok": self.recipe_ok, "failures": [] if self.recipe_ok else ["too few clips"]},
                  "data_commit": {"commit_id": "c" * 64, "datasets": {}},
                  "snapshot_code": {"path": f"/workspace/staging/snapshots/{args.get('snapshot_id')}"}}[name]
        return NS(is_error=False, structured_content=result, content=[])


def _builder(o, role_name, ctx, session):
    roles = (o.recipe_roles(ctx, session, []) if role_name == "data_engineer" else o.edit_roles(ctx, session, [], None))
    return roles[1][0]


def test_the_data_engineers_hand_back_is_checked_then_snapshotted(orch):
    o, replies, _ = orch
    ctx = _recipe_ctx(tunable_rules={"optimizer.max_steps": {"type": "int"}})
    session = FakeSession()
    engineer = _builder(o, "data_engineer", ctx, session)
    replies["data_engineer"] = [
        ("", [("submit_data_engineer", {"report": "r", "data_commit": "c1"})]),
        ("", [("submit_data_engineer", {"report": "r", "data_commit": "c1", "recipe": {"optimizer.max_steps": 9.6},
                                        "rationale": "why"})])]
    value = asyncio.run(engineer.run("plan"))
    assert value["recipe"] == {"optimizer.max_steps": 10} and value["snapshot_id"] == "s2"
    assert session.calls == [("recipe_check", {"recipe": {"optimizer.max_steps": 10}, "data_commit": "c1"}),
                             ("snapshot", {"data_commit": "c1", "recipe": {"optimizer.max_steps": 10}, "rationale": "why"})]
    replies["data_engineer"] = [("", [("submit_data_engineer", {"report": "cannot be built"})])]
    assert asyncio.run(engineer.run("plan"))["snapshot_id"] == "s3" and session.calls[-1] == ("snapshot", {})
    refused = FakeSession(recipe_ok=False)
    engineer = _builder(o, "data_engineer", ctx, refused)
    replies["data_engineer"] = [("", [("submit_data_engineer", {"report": "r", "data_commit": "c1", "recipe": {},
                                                                "rationale": "why"})]),
                                ("", [("submit_data_engineer", {"report": "r"})])]
    asyncio.run(engineer.run("plan"))
    assert [name for name, _ in refused.calls] == ["recipe_check", "snapshot"]


def test_the_coders_hand_back_needs_a_passing_self_test(orch, monkeypatch):
    o, replies, seen = orch
    results = [["agent/entry.py defines no top-level improve_recipe"], []]
    monkeypatch.setattr(o, "selftest", lambda root: results.pop(0))
    session = FakeSession()
    from ar_contract.models import EditContext
    coder = _builder(o, "coder", EditContext(), session)
    replies["coder"] = [("", [("submit_coder", {"report": "r"})])] * 2
    assert asyncio.run(coder.run("plan")) == {"report": "r", "snapshot_id": "s1"}
    refusal = [m.content for m in seen[-1][1] if m.type == "tool"][0]
    assert refusal.startswith("Error: The self-test failed. Fix these first:\nagent/entry.py defines no top-level")
    assert session.calls == [("snapshot", {})]


def test_check_roles_builds_every_role(orch, monkeypatch):
    o = orch[0]
    built = []
    real = o.Role.__init__

    def record(self, name, *a, **k):
        built.append(name)
        real(self, name, *a, **k)
    monkeypatch.setattr(o.Role, "__init__", record)
    o.check_roles()
    assert sorted(built) == sorted(["data_engineer", "recipe_planner", "recipe_reviewer", "researcher", "coder",
                                    "edit_planner", "edit_reviewer"])


def test_every_role_of_a_phase_gets_the_same_kernel_and_local_tools(orch):
    o = orch[0]
    from langchain_core.tools import StructuredTool

    async def noop() -> str:
        return ""
    kernel = {"data_query", "data_ingest", "hf_download", "read_knowledge", "caption_videos", "batched_ask",
              "job_status", "job_wait", "job_cancel"}
    ktools = [StructuredTool.from_function(coroutine=noop, name=n, description=n) for n in sorted(kernel)]
    local = {"write_file", "edit_file", "run_command", "arxiv_search", "arxiv_read", "web_search", "web_read"}
    names = lambda role: {t.name for t in role.tools}
    planner, (engineer, researcher), reviewer = o.recipe_roles(None, None, ktools)
    assert names(planner) == kernel | local | {"data_engineer", "recipe_reviewer", "researcher", "submit_result"}
    assert names(engineer) == kernel | local | {"submit_data_engineer"}
    assert names(researcher) == kernel | local | {"submit_research"}
    assert names(reviewer()) == kernel | local | {"submit_review"}
    edit = local | {"batched_ask", "job_status", "job_wait", "job_cancel", "read_knowledge", "self_test"}
    planner, (coder,), reviewer = o.edit_roles(None, None, ktools, None)
    assert names(planner) == edit | {"coder", "edit_reviewer", "submit_result"}
    assert names(coder) == edit | {"submit_coder"}
    assert names(reviewer()) == edit - {"self_test"} | {"submit_review"}      # every snapshot it reviews passed it
    run_command = lambda role: next(t for t in role.tools if t.name == "run_command").description
    assert f"in {o.AGENT_ROOT} " in run_command(coder) and f"in {planner.scratch} " in run_command(planner)


def test_a_planner_reaches_every_other_role_through_a_tool_of_its_name(orch):
    o = orch[0]
    for planner, kept, reviewer in (o.recipe_roles(None, None, []), o.edit_roles(None, None, [], None)):
        tools = {t.name: t for t in planner.tools}
        for role in (*kept, reviewer()):
            assert tools[role.name].metadata == {"ends_batch": True} and tools[role.name].description


# ---- pure helpers ----

def test_kernel_results_prefer_structured_content():
    """MCP splits a list result into one text block per item (an empty list gives no text),
    so structured content is returned JSON-encoded; errors raise ToolException."""
    from langchain_core.tools import ToolException
    from agent.tools import result_text
    text = [NS(type="text", text="a"), NS(type="text", text="b")]
    assert result_text(NS(is_error=False, structured_content={"result": []}, content=[])) == '{"result": []}'
    assert result_text(NS(is_error=False, structured_content=None, content=text)) == "a\nb"
    with pytest.raises(ToolException, match="a\nb"):
        result_text(NS(is_error=True, structured_content=None, content=text))


def test_arxiv_search_refuses_fewer_than_one_result_without_a_request(monkeypatch):
    import arxiv
    from langchain_core.tools import ToolException
    from agent.tools import arxiv_search
    monkeypatch.setattr(arxiv, "Client", None)                  # any request would fail differently
    for n in (0, -1):
        with pytest.raises(ToolException, match="^max_results must be at least 1$"):
            arxiv_search.invoke({"query": "q", "max_results": n})


def test_web_search_returns_title_url_and_snippet_and_web_read_saves_the_pages_text(tmp_path, monkeypatch):
    from agent import tools

    class Search:
        def text(self, query, max_results):
            return [{"title": f"{query} {max_results}", "href": "https://example.com/a?b=1", "body": "snippet"}]
    monkeypatch.setattr(tools, "DDGS", Search)
    assert tools.web_search.invoke({"query": "q", "max_results": 3}) == [
        {"title": "q 3", "url": "https://example.com/a?b=1", "snippet": "snippet"}]
    monkeypatch.setenv("AR_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(tools, "_fetch", lambda url: "<html><h1>Title</h1><script>x()</script><p>Body text.</p></html>")
    got = tools.web_read.invoke({"url": "https://example.com/a?b=1"})
    path = Path(got.pop("path"))
    assert got == {"chars": 16, "sections": ["Title"]} and path.parent == tmp_path / "web"
    assert path.name.startswith("example.com_a_b_1-") and path.read_text() == "Title\nBody text."
    other = tools.web_read.invoke({"url": "https://example.com/a&b=1"})["path"]     # the same name once cleaned
    assert other != str(path) and path.read_text() == "Title\nBody text."


def test_web_read_refuses_a_page_that_is_not_html_or_text(monkeypatch):
    import email.message
    import urllib.request
    from agent import tools
    from langchain_core.tools import ToolException

    class Response:
        headers = email.message.Message()
        headers["Content-Type"] = "application/pdf"
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def read(self): return b"%PDF-1.7"
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: Response())
    with pytest.raises(ToolException, match=r"^https://a\.org/p\.pdf is application/pdf, not a web page"):
        tools.web_read.func("https://a.org/p.pdf")


def test_every_listed_component_exists_in_the_seed():
    from agent.orchestration import COMPONENTS
    for component, where in COMPONENTS.items():
        assert (SEED / where.split(" ")[0].split("*")[0]).exists(), f"{component} -> {where}"


def test_selftest_passes_on_the_seed_and_catches_a_broken_entry_or_role(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_TOKEN", "t")                  # set in every container; building roles needs it
    from agent.orchestration import selftest
    copy = tmp_path / "copy"
    shutil.copytree(SEED, copy)
    assert selftest(str(copy)) == []
    (copy / "agent" / "entry.py").write_text("def edit_self(ctx, *, extra=1):\n    pass\n"
                                             "def improve_recipe(ctx):\n    pass\n")
    assert selftest(str(copy))[0] == "edit_self must take exactly one positional parameter (ctx)"
    shutil.copy(SEED / "agent" / "entry.py", copy / "agent" / "entry.py")
    (copy / "agent" / "prompts" / "coder.md").unlink()
    assert any("coder.md" in e for e in selftest(str(copy)))
    shutil.copy(SEED / "agent" / "prompts" / "coder.md", copy / "agent" / "prompts" / "coder.md")
    (copy / "agent" / "notes.md").write_text("Remember: node0004 lost on follows_subject_action.\n")
    assert selftest(str(copy)) == ["agent/notes.md:1 mentions follows_subject_action", "agent/notes.md:1 mentions node0004"]
    (copy / "agent" / "notes.md").unlink()
    (copy / "agent" / "__pycache__").mkdir(exist_ok=True)
    (copy / "agent" / "__pycache__" / "notes.py").write_text("node0004\n")     # ignored: the kernel never commits it
    assert selftest(str(copy)) == []


def test_the_self_test_tool_reports_the_result(monkeypatch):
    from agent import orchestration
    monkeypatch.setattr(orchestration, "selftest", lambda root: [])
    assert asyncio.run(orchestration.SELF_TEST.ainvoke({})) == "self-test passed"
    monkeypatch.setattr(orchestration, "selftest", lambda root: ["e1", "e2"])
    assert asyncio.run(orchestration.SELF_TEST.ainvoke({})) == "self-test failed:\ne1\ne2"


def test_plan_fields_are_capped_so_a_plan_cannot_dictate_file_contents():
    from pydantic import ValidationError
    from agent.orchestration import PLAN_FIELD_CHARS, DataPlan, EditPlan
    assert PLAN_FIELD_CHARS == 4000
    ok = dict(problem="p", evidence="e", mechanism="m", check="c")
    EditPlan(**ok)
    EditPlan(**{**ok, "evidence": "x" * 2800})            # the longest evidence a real plan carried
    with pytest.raises(ValidationError, match="at most 4000"):
        EditPlan(**{**ok, "mechanism": "x" * 5800})       # the shortest plan that dictated file contents
    assert DataPlan(hypothesis="h", expected_change="c", data="d").constraints == ""
    assert EditPlan(**ok).constraints == ""


# ---- prompts ----

ROLES = ("edit_planner", "coder", "edit_reviewer", "recipe_planner", "data_engineer", "recipe_reviewer", "researcher")


def test_each_role_has_its_prompt_file_used_as_is(orch):
    o = orch[0]
    assert sorted(p.stem for p in (SEED / "agent" / "prompts").glob("*.md")) == sorted([*ROLES, "compact"])
    for role in ROLES:
        text = (SEED / "agent" / "prompts" / f"{role}.md").read_text()
        assert o.Role(role, lambda s: "", [], "submit_x", Schema.Report).system == text
        assert "{" not in text and text.startswith("You are the ")


def test_prompts_have_no_node_facts_wrapped_lines_or_dated_notes():
    from ar_contract.static import mentions
    assert mentions(SEED) == []
    for role in ROLES:
        text = (SEED / "agent" / "prompts" / f"{role}.md").read_text()
        assert not any(line.count("`") % 2 for line in text.splitlines()), f"{role}: inline code wraps"
        assert "*(20" not in text, f"{role}: dated note"


def test_the_held_out_rule_is_in_the_data_prompts_and_the_node_rule_in_the_edit_prompts():
    read = lambda role: (SEED / "agent" / "prompts" / f"{role}.md").read_text()
    for role in ("recipe_planner", "data_engineer", "recipe_reviewer", "researcher"):
        assert "The evaluation set is held out." in read(role)
    for role in ("edit_planner", "coder"):
        assert "write no specific node, nor its scores or metrics, into the change" in read(role)


# ---- both entry points against the kernel services -------------------------------------------

C0 = "dc1"                                           # the mock data_commit id


def _call(name, args):
    from ar_kernel.gateway.mock import function_call
    return function_call(name, args, f"call_{uuid.uuid4().hex[:12]}")


def _text(text):
    from ar_kernel.gateway.mock import message
    return message(text)


PLAN = {"hypothesis": "more walking clips", "expected_change": "camera path accuracy up",
        "data": "forward-walking clips with poses from the pool"}
EDIT_PLAN = {"problem": "the planner sees too many siblings", "evidence": "the first message is long",
             "mechanism": "show fewer siblings in the briefing", "check": "fewer planner compactions"}


def _scripts():
    """Replies in call order; SNAPk becomes the id of the script's k-th snapshot."""
    recipe = [
        [_call("data_engineer", {**PLAN, "data": "x" * 4001})],                        # planner: over the cap
        [_call("data_engineer", PLAN), _call("data_query", {})],                       # the query is not run
        [_call("data_query", {}), _call("no_such_tool", {}),                           # engineer
         _call("hf_download", {"repo": "x/y", "revision": "main", "patterns": ["*.mp4"]})],
        [_call("submit_data_engineer", {"report": "r", "data_commit": C0})],           # refused: not all three
        [_call("submit_data_engineer", {"report": "downloads are disabled; the pool has clips"})],      # SNAP1
        [_text("ENGINEER SUMMARY 1")],                                                  # compaction on delegation
        [_call("recipe_reviewer", {"snapshot_id": "SNAP1", "focus": "whether anything was built"})],   # planner
        [_call("submit_review", {"verdict": "falls_short", "findings": "no data commit"})],
        [_call("submit_result", {"snapshot_id": "SNAP1", "summary": "s", "train": True})],   # planner: refused
        [_call("researcher", {"question": "Do the pool's clips cover walking?"})],
        [_call("submit_research", {"findings": "they do", "evidence": "data_query"})],
        [_text("RESEARCHER SUMMARY")],
        [_call("data_engineer", {**PLAN, "hypothesis": "pool clips suffice"})],
        [_call("submit_data_engineer", {"report": "pool clips, 200 steps", "data_commit": C0,      # SNAP2
                                        "recipe": {"optimizer.max_steps": 200.4, "optimizer.lr": 1e-5},
                                        "rationale": "fits the data"})],
        [_text("ENGINEER SUMMARY 2")],
        [_call("submit_result", {"snapshot_id": "SNAP2", "summary": "Pool clips suffice; trained for 200 steps.",
                                 "train": False})],                                     # submitted without a review
    ]
    accept = [
        [_call("recipe_reviewer", {"snapshot_id": "e" * 32})],
        [_call("submit_review", {"verdict": "carries_out_plan", "findings": "it holds what the summary says"})],
        [_call("submit_result", {"snapshot_id": "e" * 32, "summary": "The first phase's data is enough.", "train": True})],
    ]
    edit = [
        [_call("run_command", {"command": "pwd && touch notes.txt"}),                   # planner: in its scratch
         _call("run_command", {"command": "touch $AR_AGENT_DIR/agent/stray.py"})],      # reverted: /agent is the coder's
        [_call("submit_result", {"snapshot_id": "nope", "summary": "nothing to do"})],  # refused: nothing handed back
        [_call("coder", {**EDIT_PLAN, "problem": ""})],                                 # invalid: no problem
        [_call("coder", EDIT_PLAN)],
        [_call("edit_file", {"path": "agent/entry.py", "old_string": "def edit_self(ctx: EditContext)",
                             "new_string": "def edit_self(ctx: EditContext, extra)"})],       # coder: breaks the self-test
        [_call("submit_coder", {"report": "too early"})],
        [_call("edit_file", {"path": "agent/entry.py", "old_string": "def edit_self(ctx: EditContext, extra)",
                             "new_string": "def edit_self(ctx: EditContext)"})],
        [_call("edit_file", {"path": "agent/briefing.py", "old_string": "SIBLINGS_SHOWN = 10",
                             "new_string": "SIBLINGS_SHOWN = 8"})],
        [_call("submit_coder", {"report": "The briefing now shows eight siblings."})],                 # SNAP1
        [_text("CODER SUMMARY")],                                                       # compaction on delegation
        [_call("edit_reviewer", {"snapshot_id": "SNAP1"})],                             # planner
        [_call("run_command", {"command": "grep -c 'SIBLINGS_SHOWN = 8' $AR_AGENT_DIR/agent/briefing.py"})],  # reviewer
        [_call("submit_review", {"verdict": "carries_out_plan", "findings": "briefing.py shows eight"})],
        [_call("submit_result", {"snapshot_id": "SNAP1", "summary": "Fewer siblings in the planner's context."})],
    ]
    return {"recipe": recipe, "edit": edit, "accept": accept}


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    from ar_kernel.config import KernelConfig
    from ar_kernel.contract.verify import _MockBatchedAsk, _MockCaption, _MockData, _MockHf
    from ar_kernel.gateway.app import create_gateway_app
    from ar_kernel.gateway.mock import MockBook
    from ar_kernel.gateway.store import CallStore
    from ar_kernel.services import RunServices, socket_dir_for
    from ar_kernel.tools.batched_ask import register_batched_ask_tool
    from ar_kernel.tools.captioner import register_caption_tool
    from ar_kernel.tools.context import TokenRegistry
    from ar_kernel.tools.data_tools import register_data_tools
    from ar_kernel.tools.hf_tools import register_hf_tools
    from ar_kernel.tools.jobs import JobQueue, register_job_tools
    from ar_kernel.tools.server import ToolKit, build_tool_app, new_mcp
    from ar_kernel.tools.knowledge import register_knowledge_tool
    from ar_kernel.tools.snapshot import SnapshotStore, register_snapshot_tool
    from ar_kernel.vcs.agents_repo import AgentsRepo
    run = tmp_path_factory.mktemp("run")
    repo = AgentsRepo(run / "agents.git")
    repo.init(SEED)
    book = MockBook.default()
    for name, script in _scripts().items():
        book.add(name, script)

    class NamingStore(SnapshotStore):
        """Puts each snapshot's real id where its script says SNAPk."""
        taken: dict = {}

        def take(self, caller, *args):
            out = super().take(caller, *args)
            k = self.taken[caller.mock_script] = self.taken.get(caller.mock_script, 0) + 1
            for reply in book._scripts.get(caller.mock_script, []):
                for item in reply:
                    if "arguments" in item:
                        item["arguments"] = item["arguments"].replace(f"SNAP{k}", out["snapshot_id"])
            return out

    class SeenStore(CallStore):
        """Keeps each request as the gateway forwards it: (node, role label, body)."""
        requests: list = []

        def begin(self, caller, endpoint, body, tool=None, role=None):
            self.requests.append((caller.node, role, body))
            return super().begin(caller, endpoint, body, tool=tool, role=role)

    registry, queue = TokenRegistry(), JobQueue(run, threading.Lock(), wait_cap_s=5.0)
    kit, mcp = ToolKit(registry, run), new_mcp(registry)
    register_data_tools(mcp, kit, _MockData())
    register_snapshot_tool(mcp, kit, NamingStore(run, repo, _MockData().usable))
    register_hf_tools(mcp, kit, _MockHf())
    register_job_tools(mcp, kit, queue)
    queue.register(_MockCaption())
    register_caption_tool(mcp, kit, queue)
    queue.register(_MockBatchedAsk(KernelConfig.load()))
    register_batched_ask_tool(mcp, kit, queue)
    register_knowledge_tool(mcp, kit)
    services = RunServices(socket_dir_for(run))
    store = SeenStore(run)
    services.start(create_gateway_app(registry=registry, store=store, allowed_models={"mock-model"},
                                      upstream=None, mocks=book), build_tool_app(mcp))
    yield store, registry, services, repo, run
    services.stop()
    queue.shutdown()


def _run(kernel, tmp_path, kind, script, node, ctx):
    store, registry, services, repo, _ = kernel
    agent = tmp_path / "agent_copy"
    shutil.copytree(SEED, agent, ignore=shutil.ignore_patterns("__pycache__"))
    ws, ctx_dir = tmp_path / "ws", tmp_path / "ctx"
    ws.mkdir(), ctx_dir.mkdir()
    (ctx_dir / "context.json").write_text(json.dumps(ctx))
    edits = kind == "edit_self"
    caller = registry.issue(node=node, phase=kind, attempt=1, workspace_host=ws, staging_host=tmp_path,
                            mock_script=script, agent_host=agent if edits else None,
                            base_commit=repo.commit_tree(agent, None, "copy") if edits else None)
    env = {**os.environ, "AR_SOCKET_DIR": str(client_dir(services)), "AR_TOKEN": caller.token,
           "AR_DEFAULT_MODEL": "mock-model", "AR_WORKSPACE": str(ws), "AR_CONTEXT_DIR": str(ctx_dir),
           "AR_AGENT_DIR": str(agent)}
    proc = subprocess.run([sys.executable, "-m", "ar_contract.run", kind], env=env, cwd=REPO,
                          capture_output=True, text=True, timeout=300)
    registry.revoke(caller.token)
    return proc, json.loads((ws / "result.json").read_text()), agent


def _tool_outputs(store, node) -> list[str]:
    """Every tool result the agent sent back to the model (Chat Completions `tool` messages)."""
    out = []
    for n, _, body in store.requests:
        if n == node:
            out += [m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
                    for m in body["messages"] if m.get("role") == "tool"]
    return out


def _by_role(store, node) -> dict[str, list[dict]]:
    """Request bodies by their role label."""
    out: dict[str, list[dict]] = {}
    for n, role, body in store.requests:
        if n == node:
            out.setdefault(role, []).append(body)
    return out


def _tools_of(bodies) -> set[str]:
    return {t["function"]["name"] for body in bodies for t in body.get("tools") or []}


def _users(bodies) -> list[str]:
    return [str(m["content"]) for m in bodies[-1]["messages"] if m.get("role") == "user"]


def test_chat_model_works_sync_and_async_over_the_socket(kernel, tmp_path, monkeypatch):
    """Both the sync and the async client reach the chat model over the socket."""
    _, registry, services, _, _ = kernel
    caller = registry.issue(node="n-chat", phase="edit_self", attempt=1, workspace_host=tmp_path,
                            staging_host=tmp_path, mock_script="smoke")
    monkeypatch.setenv("AR_SOCKET_DIR", str(client_dir(services)))
    monkeypatch.setenv("AR_TOKEN", caller.token)
    monkeypatch.setenv("AR_DEFAULT_MODEL", "mock-model")
    from langchain_core.messages import HumanMessage
    from ar_contract.client import chat_model
    model = chat_model()
    assert model.invoke([HumanMessage("ping")]).text == "ok"
    assert asyncio.run(model.ainvoke([HumanMessage("ping")])).text == "ok"
    registry.revoke(caller.token)




@pytest.mark.parametrize("kind", ["edit_self", "improve_recipe"])
def test_dry_run_against_the_kernel_services_returns_a_real_snapshot(kernel, tmp_path, kind):
    from ar_kernel.tools import snapshot
    store, _, _, repo, run = kernel
    proc, body, _ = _run(kernel, tmp_path, kind, "smoke", f"dry-{kind}", {"dry_run": True})
    assert proc.returncode == 0 and body["ok"], (body, proc.stderr[-2000:])
    sid = body["result"]["snapshot_id"]
    if kind == "edit_self":
        assert snapshot.edit_snapshot(repo, "dry-edit_self", "edit_self", 1, sid) == sid
    else:
        assert snapshot.recipe_snapshot(run, "dry-improve_recipe", "improve_recipe", 1, sid)["data_commit"] == C0
    assert set(_by_role(store, f"dry-{kind}")) == {"ping"}


def test_a_recipe_review_takes_this_phases_handbacks_and_earlier_snapshots_with_a_result(orch):
    o = orch[0]
    from langchain_core.tools import ToolException
    good = {"path": "/earlier/1", "summary": "built it", "snapshot_id": "e1",
            "snapshot": {"data_commit": "c", "recipe": {}, "rationale": "why"}}
    ctx = NS(earlier_phases=[good, {"path": "/earlier/2", "summary": "s", "snapshot_id": "e2", "snapshot": None}])
    handback = {"snapshot_id": "a"}
    find = o.recipe_reviewable(ctx, [handback])
    assert find(o.ReviewRequest(snapshot_id="a")) is handback and find(o.ReviewRequest(snapshot_id="e1")) is good
    with pytest.raises(ToolException, match="The ones you can have reviewed: e1, a\\.$"):
        find(o.ReviewRequest(snapshot_id="e2"))
    briefing = o.earlier_briefing(good)
    assert "Summary: built it" in briefing and '"snapshot_id": "e1"' in briefing
    assert "/earlier/1/tool_output/recipe_planner-data_engineer-* file" in briefing
    assert "That plan may revise earlier ones: they are in the same folder's recipe_planner-data_engineer-* files" in briefing


def test_the_edit_review_request_says_nothing_of_earlier_phases(orch):
    o = orch[0]
    assert "earlier" not in o.ReviewRequest.__doc__ and "earlier" in o.RecipeReviewRequest.__doc__


def test_a_later_phase_reviews_and_trains_an_earlier_snapshot(kernel, tmp_path):
    store, *_ = kernel
    earlier = [{"path": "/earlier/1", "summary": "built the set", "clips_ingested": 3, "snapshot_id": "e" * 32,
                "snapshot": {"data_commit": C0, "recipe": {"optimizer.lr": 1e-5}, "rationale": "fits"}}]
    proc, body, _ = _run(kernel, tmp_path, "improve_recipe", "accept", "n-accept",
                         {"tunable_rules": {"optimizer.lr": {"type": "float"}}, "lora_allowlist": [[48, 48]],
                          "earlier_phases": earlier})
    assert proc.returncode == 0 and body["ok"], (body, proc.stderr[-2000:])
    assert body["result"] == {"snapshot_id": "e" * 32, "summary": "The first phase's data is enough.", "train": True}
    roles = _by_role(store, "n-accept")
    assert set(roles) == {"recipe_planner", "recipe_reviewer"}
    assert "<earlier_phase>" in _users(roles["recipe_reviewer"])[0]
    assert _users(roles["recipe_planner"])[0].endswith("Work on this node's data and submit the result.")


def test_improve_recipe_full_flow(kernel, tmp_path):
    from ar_kernel.tools import snapshot
    store, _, _, _, run = kernel
    ctx = {"tunable_rules": {"optimizer.max_steps": {"type": "int"}, "optimizer.lr": {"type": "float"}},
           "lora_allowlist": [[48, 48]], "target_skill": {"name": "rain starting", "sentence": "rain begins",
                                                          "description": "d"}}
    proc, body, _ = _run(kernel, tmp_path, "improve_recipe", "recipe", "n-recipe", ctx)
    assert proc.returncode == 0 and body["ok"], (body, proc.stderr[-2000:])
    result = body["result"]
    assert result["summary"] == "Pool clips suffice; trained for 200 steps."
    assert snapshot.recipe_snapshot(run, "n-recipe", "improve_recipe", 1, result["snapshot_id"]) == {
        "has_result": True, "data_commit": C0, "recipe": {"optimizer.max_steps": 200, "optimizer.lr": 1e-5},
        "rationale": "fits the data"}                                                   # int coerced
    outputs = _tool_outputs(store, "n-recipe")
    for fragment in ("Error: invalid arguments for data_engineer:\ndata: ", "Not run: data_engineer ran in this turn",
                     "Error: no_such_tool is not a valid tool", "Give data_commit, recipe, and rationale together",
                     "No earlier phase submitted a snapshot with a data commit and a recipe, so this phase "
                     "cannot train."):
        assert any(fragment in o for o in outputs), fragment
    assert any(o.startswith("Error: ") and "ToolException" not in o and "downloads are disabled" in o
               for o in outputs)                                                 # kernel tool error reported
    roles = _by_role(store, "n-recipe")
    assert set(roles) == {"recipe_planner", "data_engineer", "recipe_reviewer", "researcher"}
    shared = {"hf_search", "hf_download", "data_query", "data_fetch", "data_ingest", "data_commit", "caption_videos",
              "batched_ask", "job_wait", "read_knowledge", "run_command", "arxiv_search"}
    for role, own in (("recipe_planner", {"data_engineer", "recipe_reviewer", "researcher", "submit_result"}),
                      ("data_engineer", {"submit_data_engineer"}), ("recipe_reviewer", {"submit_review"}),
                      ("researcher", {"submit_research"})):
        assert shared | own <= _tools_of(roles[role]) and not {"snapshot", "snapshot_code"} & _tools_of(roles[role]), role
    engineer = _users(roles["data_engineer"])
    assert engineer[0].startswith("<context>") and "<plan>" in engineer[0] and "- name: rain starting" in engineer[0]
    assert "LoRA (rank/alpha): 48/48." in engineer[0]
    # its last request compacts on delegation; the revised plan came after the first compaction's summary
    assert engineer[-2].startswith("The planner revised the plan.") and "pool clips suffice" in engineer[-2]
    assert "ENGINEER SUMMARY 1" in engineer[0] and engineer[-1] == (SEED / "agent" / "prompts" / "compact.md").read_text()
    reviewer_first = _users(roles["recipe_reviewer"])[0]                # the stored plan and report, and the focus
    assert "<plan>" in reviewer_first and "<report>\ndownloads are disabled; the pool has clips\n</report>" in reviewer_first
    assert '"data_commit": null' in reviewer_first and reviewer_first.endswith("<focus>\nwhether anything was built\n</focus>")
    assert _users(roles["researcher"])[0].endswith("</context>\n\nDo the pool's clips cover walking?")
    returned = [json.loads(m["content"]) for m in roles["recipe_planner"][-1]["messages"]
                if m.get("role") == "tool" and m["content"].startswith("{\n")]
    assert [sorted(r) for r in returned] == [["report", "snapshot_id"], ["findings", "note", "verdict"],
                                             ["evidence", "findings", "open"], ["report", "snapshot_id"]]
    from agent.orchestration import REVIEW_NOTE
    assert returned[1]["note"] == REVIEW_NOTE                           # with the recipe reviewer's verdict
    assert {p.name.split("-")[0] for p in (tmp_path / "ws" / "tool_output").iterdir()} == {
        "recipe_planner", "data_engineer", "recipe_reviewer", "researcher"}
    assert sorted(p.name for p in (tmp_path / "ws" / "scratch").iterdir()) == ["data_engineer-1", "researcher-2"]   # kept
    assert not (tmp_path / "ws" / "staging" / ".guard").exists()


def test_edit_self_plans_builds_reviews_and_accepts_a_snapshot(kernel, tmp_path):
    store, _, _, repo, _ = kernel
    from ar_kernel.tools import snapshot
    proc, body, agent = _run(kernel, tmp_path, "edit_self", "edit", "n-edit", {})
    assert proc.returncode == 0 and body["ok"], (body, proc.stderr[-2000:])
    sid = body["result"]["snapshot_id"]
    assert body["result"]["summary"] == "Fewer siblings in the planner's context."
    assert snapshot.edit_snapshot(repo, "n-edit", "edit_self", 1, sid) == sid
    assert "SIBLINGS_SHOWN = 8" in git_file(repo, sid, "agent/briefing.py")
    assert not (agent / "agent" / "stray.py").exists() and "SIBLINGS_SHOWN = 8" in (agent / "agent" / "briefing.py").read_text()
    assert not any("belongs to coder: agent/briefing.py" in o for o in _tool_outputs(store, "n-edit"))
    outputs = _tool_outputs(store, "n-edit")
    for fragment in (f"Error: run_command changed files in {agent}, which belongs to coder: agent/stray.py (reverted)",
                     "nope is not a snapshot handed back in this conversation. The ones you can accept: none yet.",
                     "Error: invalid arguments for coder:\nproblem: ",
                     "Error: The self-test failed. Fix these first:\nedit_self must take exactly one positional",
                     "exit 0\n1\n"):
        assert any(fragment in o for o in outputs), fragment
    planner_scratch = next(o for o in outputs if o.startswith("exit 0\n") and "/scratch/edit_planner-" in o)
    assert planner_scratch.split("\n")[1].startswith(str(tmp_path / "ws" / "scratch" / "edit_planner-"))
    roles = _by_role(store, "n-edit")
    assert set(roles) == {"edit_planner", "coder", "edit_reviewer"}
    shared = {"batched_ask", "job_status", "job_wait", "job_cancel", "read_knowledge", "run_command", "arxiv_search"}
    for role, own in (("edit_planner", {"coder", "edit_reviewer", "submit_result", "self_test"}),
                      ("coder", {"submit_coder", "self_test"}), ("edit_reviewer", {"submit_review"})):
        assert shared | own <= _tools_of(roles[role]), role
        assert not {"data_ingest", "hf_download", "caption_videos", "snapshot", "snapshot_code"} & _tools_of(roles[role]), role
    assert "self_test" not in _tools_of(roles["edit_reviewer"])           # every snapshot it reviews passed it
    reviewed = re.search(r"its code, as the coder handed it back, is in (\S+)\n", _users(roles["edit_reviewer"])[0])[1]
    assert (tmp_path / Path(reviewed).relative_to("/workspace/staging") / "agent" / "briefing.py").is_file()
    coder_first = _users(roles["coder"])[0]
    assert coder_first.startswith("<context>") and "- Components of this agent:" in coder_first and "<plan>" in coder_first


@pytest.mark.sandbox
def test_seed_agent_passes_contract_verification(tmp_path):
    """On a context with a lineage and siblings, as a real node gets: the dry run builds every context."""
    from ar_contract.models import EditContext, RecipeContext
    from ar_kernel.config import KernelConfig
    from ar_kernel.contract.verify import ContractHarness, verify_contract
    from ar_kernel.vcs.agents_repo import AgentsRepo
    repo = AgentsRepo(tmp_path / "agents.git")
    commit = repo.init(SEED)
    harness = ContractHarness(KernelConfig.load(), tmp_path / "run", repo)
    harness.start()
    try:
        common = dict(dry_run=True)
        edit = EditContext(**common, lineage=_edit_lineage(3), siblings=_edit_lineage(3)[1:])
        recipe = RecipeContext(**common, lineage=_data_lineage(3), siblings=_data_lineage(3)[1:], metric_guide=GUIDE,
                               n_gpus=4, clip_pool_size=7,
                               tunable_rules={"optimizer.lr": {"type": "float", "min": 0, "min_exclusive": True}},
                               recipe_guide={"optimizer.lr": {"base": 1e-4, "meaning": "peak rate"}},
                               lora_allowlist=[[64, 64]])
        report = verify_contract(cfg=KernelConfig.load(), run_dir=tmp_path / "run", run_id="seed", repo=repo,
                                 commit=commit, harness=harness,
                                 node="root", attempt=1,
                                 contexts={"edit_self": edit.model_dump(mode="json"),
                                           "improve_recipe": recipe.model_dump(mode="json")})
    finally:
        harness.stop()
    assert report.ok, report.to_record()
