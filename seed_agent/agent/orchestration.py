"""The roles, their tools and the phases."""
from __future__ import annotations

import asyncio
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

from ar_contract.client import chat_model, mcp_session
from ar_contract.models import EditContext, EditResult, RecipeContext, RecipeResult
from ar_contract.static import mentions, static_check
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, Field

from .briefing import (coder_context, data_engineer_context, edit_planner_context, edit_reviewer_context,
                       recipe_planner_context, recipe_reviewer_context, researcher_context)
from .entry import AGENT_ROOT, BRIEF_CHARS, COMPACT_AT, CONTEXT_WINDOW, MAX_ROUNDS, MODEL, WORKSPACE
from .harness import CONTINUATION, Guard, bind, remove_tree, run_loop, summarize
from .tools import kernel_tools, local_tools, result_text

AGENT_PKG = Path(__file__).resolve().parent
SCRATCH = Path(WORKSPACE) / "scratch"
GUARD_DIR = str(Path(WORKSPACE) / "staging" / ".guard")
PLAN_FIELD_CHARS = 4000                       # chars per plan field
REMIND = ("Your last message made no tool call, which ends your turn. Keep working with the tools; when the "
          "work is done, call {tool}. Nothing is recorded unless you call {tool}.")
REMINDERS = 4
EDIT_KERNEL_TOOLS = {"batched_ask", "job_status", "job_wait", "job_cancel", "read_knowledge"}

COMPONENTS = {
    "tools": "agent/tools.py -- the agent's own tools and the adapter for kernel tools",
    "orchestration": "agent/orchestration.py -- the roles and how work passes between them",
    "briefing": "agent/briefing.py -- each role's context",
    "harness": "agent/harness.py -- the single-agent loop logic",
    "prompts": "agent/prompts/*.md -- the role prompts and the compaction prompt",
    "entry": "agent/entry.py -- the two entry points, and the settings",
    "requirements": "agent/requirements.txt -- the packages installed before every phase",
}


class NoSubmission(RuntimeError):
    """A role ended its turn without submitting."""


def brief(text: str) -> str:
    if len(text) > BRIEF_CHARS:
        text = text[:BRIEF_CHARS] + " ...[truncated: the full context is in /context/context.json]"
    return f"<context>\n{text.strip()}\n</context>"


class Role:
    """One role: prompt, context, tools, a submit tool, its conversation and scratch folder."""
    _ids = itertools.count(1)

    def __init__(self, name: str, context, tools: list, submit: str, schema: type[BaseModel], check=None, *,
                 owns: str | None = None, guard: Guard | None = None,
                 compact_on_delegation: bool = False) -> None:
        """`compact_on_delegation` summarizes this role before handing control to another."""
        self.name, self.context_fn, self.submit, self.guard = name, context, submit, guard
        self.compact_on_delegation = compact_on_delegation
        self.scratch = SCRATCH / f"{name}-{next(Role._ids)}"
        self.system = (AGENT_PKG / "prompts" / f"{name}.md").read_text()
        self.messages: list = []
        self.context: str | None = None
        self.pinned = ""
        self._compacted_tail = None
        self.value: dict | None = None

        async def accept(**kwargs) -> str:
            value = schema.model_validate(kwargs).model_dump()
            value.update((await check(value) if check is not None else None) or {})
            self.value = value
            return json.dumps({"submitted": value}, ensure_ascii=False)

        self.tools = [*tools, *local_tools(owns or str(self.scratch)),
                      StructuredTool(name=submit, description=schema.__doc__ or submit, args_schema=schema,
                                     coroutine=accept, return_direct=True)]
        self.model = chat_model(MODEL, role=name)
        self.model.bind_tools(self.tools)          # validates the tool schemas

    async def run(self, briefing: str) -> dict:
        """Works on `briefing` until the submit is accepted; returns the submission."""
        self.scratch.mkdir(parents=True, exist_ok=True)
        if self.context is None:
            self.context = brief(self.context_fn(str(self.scratch)))
        self.pinned = f"{self.context}\n\n{briefing}"
        self.value = None
        self.messages.append(HumanMessage(content=briefing if len(self.messages) else self.pinned))
        for k in range(REMINDERS + 1):
            if k:
                self.messages.append(HumanMessage(content=REMIND.format(tool=self.submit)))
            self.messages = await run_loop(self.model, self.tools, self.system, self.messages, role=self.name,
                                           compact_at=COMPACT_AT, context_window=CONTEXT_WINDOW,
                                           guard=self.guard, compact=self.compact)
            if self.value is not None:
                return self.value
        raise NoSubmission(f"{self.name} ended its turn without calling {self.submit}, after {REMINDERS} reminders")

    async def compact(self) -> None:
        """Atomically summarize once per history tail, retaining a pending call or final user message."""
        last = self.messages[-1]
        if last is self._compacted_tail:
            return
        pending = isinstance(last, HumanMessage) or isinstance(last, AIMessage) and last.tool_calls
        history, kept = (self.messages[:-1], [last]) if pending else (self.messages, [])
        head = [SystemMessage(content=self.system)] if self.system is not None else []
        summary = await summarize(self.model, bind(self.model, self.tools), self.tools, [*head, *history])
        self.messages[:] = [HumanMessage(content=f"{self.pinned}\n\n{CONTINUATION.format(summary=summary)}"), *kept]
        self._compacted_tail = self.messages[-1]

    async def handoff(self) -> None:
        """Prepare this role's history before another role takes control."""
        if self.compact_on_delegation:
            await self.compact()

    def close(self) -> None:
        remove_tree(self.scratch)


async def ping() -> str:
    """One model call, for the dry run."""
    messages = await run_loop(chat_model(MODEL, role="ping"), [], "Reply with the single word ok.",
                              [HumanMessage(content="ping")], role="ping", compact_at=COMPACT_AT,
                              context_window=CONTEXT_WINDOW)
    return messages[-1].text


def plan_text(length: str, description: str, **kwargs):
    return Field(max_length=PLAN_FIELD_CHARS, description=f"{description} ({length})", **kwargs)


class Review(BaseModel):
    """Submit your review of the build."""
    verdict: Literal["carries_out_plan", "falls_short"]
    findings: str = Field(min_length=1, description="each problem with where it shows, most important first; "
                                                    "which ones decide the verdict; what you checked")


class ReviewRequest(BaseModel):
    """Have a new reviewer check a snapshot handed back in this conversation. Returns its verdict and findings."""
    snapshot_id: str = Field(min_length=1, description="the id of the snapshot to review")
    focus: str = plan_text("optional", "what the review should look at first", default="")


class Question(BaseModel):
    """Ask the researcher a question. It gathers the evidence itself and returns its findings, the evidence for them, and what is still open. It keeps its conversation across questions."""
    question: str = plan_text("a short paragraph", "what you want to know, and what you already know about it",
                              min_length=1)


class Research(BaseModel):
    """Submit your answer to the planner."""
    findings: str = Field(min_length=1, description="the answer, most important first, each finding with how sure it is")
    evidence: str = Field(min_length=1, description="where each finding shows: file, command and output, clip, or source")
    open: str = Field("", description="what you could not settle, and what would settle it")


def agent_tool(name: str, schema: type[BaseModel], run, *, caller, check=lambda arguments: None) -> StructuredTool:
    """A tool that hands control to another role: `run(arguments)` runs it and returns what the caller gets back.
    `caller` resolves the calling role when the tool is invoked. A call `check` refuses does not count."""
    calls = 0

    async def call(**kwargs) -> str:
        nonlocal calls
        if calls >= MAX_ROUNDS:
            raise ToolException(f"No calls left: {name} was called {MAX_ROUNDS} times in this conversation.")
        arguments = schema.model_validate(kwargs)
        check(arguments)
        calls += 1
        await caller().handoff()
        return json.dumps(await run(arguments), indent=1, ensure_ascii=False)

    return StructuredTool(name=name, description=schema.__doc__, args_schema=schema, coroutine=call,
                          metadata={"ends_batch": True})


def build(builder: Role, handbacks: list):
    """Run the builder on a plan and keep what it hands back, with the plan."""
    async def run(plan: BaseModel) -> dict:
        briefing = f"<plan>\n{plan.model_dump_json(indent=1)}\n</plan>"
        built = await builder.run(f"The planner revised the plan.\n\n{briefing}" if builder.messages else briefing)
        await builder.handoff()
        handbacks.append({"plan": briefing, **built})
        return {"snapshot_id": built["snapshot_id"], "report": built["report"]}
    return run


def handed_back(handbacks: list):
    """The handback a review request names; refuses a snapshot not handed back in this conversation."""
    def check(request: ReviewRequest) -> dict:
        handback = next((h for h in handbacks if h["snapshot_id"] == request.snapshot_id), None)
        if handback is None:
            ids = ", ".join(h["snapshot_id"] for h in handbacks) or "none yet"
            raise ToolException(f"{request.snapshot_id} is not a snapshot handed back in this conversation. The "
                                f"ones you can have reviewed: {ids}.")
        return handback
    return check


def review(reviewer, handbacks: list, describe):
    """Run a new reviewer on a snapshot handed back in this conversation."""
    async def run(request: ReviewRequest) -> dict:
        handback = handed_back(handbacks)(request)
        focus = f"\n\n<focus>\n{request.focus}\n</focus>" if request.focus else ""
        briefing = await describe(handback) + focus
        role = reviewer()
        try:
            found = await role.run(briefing)
            await role.handoff()
            return found
        finally:
            role.close()
    return run


def research(researcher: Role):
    """Run the researcher on a question."""
    async def run(asked: Question) -> dict:
        found = await researcher.run(asked.question)
        await researcher.handoff()
        return found
    return run


def result_check(handbacks: list, needs_result: bool):
    async def check(value: dict) -> None:
        needs = needs_result and value["train"]
        valid = [h["snapshot_id"] for h in handbacks if not needs or h.get("data_commit")]
        if value["snapshot_id"] not in valid:
            raise ToolException(f"{value['snapshot_id']} is not a snapshot handed back in this conversation"
                                f"{' with a data commit and a recipe' if needs else ''}. The ones you can "
                                f"accept: {', '.join(valid) or 'none yet'}.")
    return check


class EditSubmit(EditResult):
    """End the phase with the snapshot you accept and the node's summary."""


class RecipeSubmit(RecipeResult):
    """End this phase with a snapshot handed back in it: train it, which needs one with a data commit and a recipe, or have the improve_recipe phase run again for more data."""


async def snapshot(session, args: dict) -> str:
    return json.loads(result_text(await session.call_tool("snapshot", args)))["snapshot_id"]


# ---- improve_recipe ----

class DataPlan(BaseModel):
    """Brief the data engineer. It builds what the plan says and returns the snapshot id of its work and its report. It keeps its conversation across calls."""
    hypothesis: str = plan_text("one or two sentences", "the one data idea this node tests, and what in "
                                "earlier nodes suggests it", min_length=1)
    expected_change: str = plan_text("a sentence", "which metrics or groups should move, and in which direction",
                                     min_length=1)
    data: str = plan_text("a short paragraph", "what the training set should contain and where it comes from "
                          "(sources you checked exist); not the steps to build it", min_length=1)
    constraints: str = plan_text("optional", "what the engineer must keep or must not do, if anything", default="")


class DataHandback(BaseModel):
    """Hand back to the planner: your report, and the data commit and recipe when the data is ready."""
    report: str = Field(min_length=1, description="what you built, how you checked it and what the checks showed, "
                                                  "where it departs from the plan, what the planner should know")
    data_commit: str | None = Field(None, min_length=1, description="the data_commit id to train on")
    recipe: dict[str, float] | None = Field(None, description="tunable key -> value")
    rationale: str | None = Field(None, min_length=1, description="the reason for each changed key's value")


def typed(recipe: dict, rules: dict) -> dict:
    return {key: int(round(value)) if rules.get(key, {}).get("type") == "int" else float(value)
            for key, value in recipe.items()}


def recipe_roles(ctx: RecipeContext | None, session, ktools: list) -> tuple:
    """(planner, the roles that keep their conversation, reviewer factory)."""
    async def built(value: dict) -> dict:
        given = [value[k] is not None for k in ("data_commit", "recipe", "rationale")]
        if any(given) and not all(given):
            raise ToolException("Give data_commit, recipe, and rationale together, or none of them.")
        if not any(given):
            return {"snapshot_id": await snapshot(session, {})}
        recipe = typed(value["recipe"], ctx.tunable_rules)
        check = json.loads(result_text(await session.call_tool(
            "recipe_check", {"recipe": recipe, "data_commit": value["data_commit"]})))
        if not check.get("ok"):
            raise ToolException(f"recipe_check failed: {check.get('failures')}")
        return {"recipe": recipe, "snapshot_id": await snapshot(session, {
            "data_commit": value["data_commit"], "recipe": recipe, "rationale": value["rationale"]})}

    async def describe(h: dict) -> str:
        shown = {k: h[k] for k in ("snapshot_id", "data_commit", "recipe", "rationale")}
        return (f"{h['plan']}\n\n<report>\n{h['report']}\n</report>\n\n"
                f"<snapshot>\n{json.dumps(shown, indent=1, ensure_ascii=False)}\n</snapshot>")

    handbacks: list = []
    caller = lambda: planner
    engineer = Role("data_engineer", lambda s: data_engineer_context(ctx, s), ktools, "submit_data_engineer",
                    DataHandback, built, owns=WORKSPACE, compact_on_delegation=True)
    reviewer = lambda: Role("recipe_reviewer", lambda s: recipe_reviewer_context(ctx, s), ktools, "submit_review",
                            Review)
    researcher = Role("researcher", lambda s: researcher_context(ctx, s), ktools, "submit_research", Research,
                      compact_on_delegation=True)
    planner = Role("recipe_planner", lambda s: recipe_planner_context(ctx, s),
                   [agent_tool("data_engineer", DataPlan, build(engineer, handbacks), caller=caller),
                    agent_tool("recipe_reviewer", ReviewRequest, review(reviewer, handbacks, describe), caller=caller,
                              check=handed_back(handbacks)),
                    agent_tool("researcher", Question, research(researcher), caller=caller), *ktools],
                   "submit_result", RecipeSubmit, result_check(handbacks, needs_result=True))
    return planner, [engineer, researcher], reviewer


async def run_task(ctx: RecipeContext) -> RecipeResult:
    async with mcp_session() as session:
        ktools = await kernel_tools(session)
        planner, kept, reviewer = recipe_roles(ctx, session, ktools)
        try:
            if ctx.dry_run:
                for role in (planner, *kept, reviewer()):
                    role.context_fn(str(role.scratch))
                commit = json.loads(result_text(await session.call_tool(
                    "data_commit", {"datasets": {}, "message": "dry run"})))["commit_id"]
                sid = await snapshot(session, {"data_commit": commit, "recipe": {}, "rationale": "dry run"})
                return RecipeResult(snapshot_id=sid, train=True, summary=f"dry run: roles and contexts built, "
                                    f"{len(ktools)} kernel tools, model said {await ping()!r}")
            return RecipeResult(**await planner.run("Plan this node's data, have it built, and submit the result."))
        finally:
            planner.close()


# ---- edit_self ----

class EditPlan(BaseModel):
    """Brief the coder. It changes /agent as the plan says and returns the snapshot id of its work and its report. It keeps its conversation across calls."""
    problem: str = plan_text("one or two sentences", "where the agent system made its roles waste effort, lack a "
                             "capability, or lose information", min_length=1)
    evidence: str = plan_text("a short paragraph", "where it shows: nodes, transcript files, process lines",
                              min_length=1)
    mechanism: str = plan_text("a short paragraph", "what should change in the agent system and in which "
                               "component, as intent; not the code or the text to write", min_length=1)
    check: str = plan_text("a sentence", "what a later reader of the process lines and transcripts would see if "
                           "it worked", min_length=1)
    constraints: str = plan_text("optional", "what the coder must keep or must not do, if anything", default="")


class CodeHandback(BaseModel):
    """Hand back to the planner. Accepted only if the self-test passes on /agent."""
    report: str = Field(min_length=1, description="what you changed and in which files, how you checked it, where "
                                                  "you departed from the plan and why, what is still open")


def committed_files(root: str) -> list[str]:
    """The files the kernel commits from `root`: every file its ignore rules keep."""
    with tempfile.TemporaryDirectory() as tmp:
        git = ["git", "--git-dir", f"{tmp}/.git", "--work-tree", root]
        subprocess.run(["git", "init", "-q", tmp], check=True, capture_output=True, text=True, timeout=60)
        out = subprocess.run([*git, "ls-files", "-z", "--others", "--exclude-standard"], check=True,
                             capture_output=True, text=True, timeout=60).stdout
    return sorted(f for f in out.split("\0") if f)


def selftest(root: str) -> list[str]:
    """The contract's checks plus building every role; returns the errors."""
    try:
        problem = static_check((Path(root) / "agent" / "entry.py").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        problem = f"cannot read agent/entry.py: {exc}"
    errors = [problem] if problem else []
    try:
        errors += mentions(root, committed_files(root))
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f"cannot list the files of {root}: {getattr(exc, 'stderr', '') or exc}")
    r = subprocess.run([sys.executable, "-c", "import agent.entry, agent.orchestration as o; o.check_roles()"],
                       cwd=root, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        errors.append(r.stderr[-6000:])
    return errors


async def _self_test() -> str:
    errors = await asyncio.to_thread(selftest, AGENT_ROOT)
    return "self-test failed:\n" + "\n".join(errors) if errors else "self-test passed"


SELF_TEST = StructuredTool.from_function(coroutine=_self_test, name="self_test",
                                         description="Run the self-test on /agent: the kernel's entry-point "
                                                     "check, the refusal of code that mentions a specific node or "
                                                     "a metric, the import, and building every role.")


def edit_roles(ctx: EditContext | None, session, ktools: list, guard: Guard | None) -> tuple:
    """(planner, the roles that keep their conversation, reviewer factory)."""
    async def built(value: dict) -> dict:
        errors = await asyncio.to_thread(selftest, AGENT_ROOT)
        if errors:
            raise ToolException("The self-test failed. Fix these first:\n" + "\n".join(errors))
        return {"snapshot_id": await snapshot(session, {})}

    async def describe(h: dict) -> str:
        code = json.loads(result_text(await session.call_tool("snapshot_code", {"snapshot_id": h["snapshot_id"]})))
        return (f"{h['plan']}\n\n<report>\n{h['report']}\n</report>\n\n"
                f"<snapshot>\n{h['snapshot_id']}: its code, as the coder handed it back, is in {code['path']}\n"
                "</snapshot>")

    kernel = [t for t in ktools if t.name in EDIT_KERNEL_TOOLS]
    tools = [*kernel, SELF_TEST]
    handbacks: list = []
    caller = lambda: planner
    coder = Role("coder", lambda s: coder_context(ctx, COMPONENTS, s), tools, "submit_coder",
                 CodeHandback, built, owns=AGENT_ROOT, guard=guard, compact_on_delegation=True)
    reviewer = lambda: Role("edit_reviewer", lambda s: edit_reviewer_context(ctx, COMPONENTS, s), kernel,
                            "submit_review", Review, guard=guard)
    planner = Role("edit_planner", lambda s: edit_planner_context(ctx, COMPONENTS, s),
                   [agent_tool("coder", EditPlan, build(coder, handbacks), caller=caller),
                    agent_tool("edit_reviewer", ReviewRequest, review(reviewer, handbacks, describe), caller=caller,
                              check=handed_back(handbacks)),
                    *tools],
                   "submit_result", EditSubmit, result_check(handbacks, needs_result=False), guard=guard)
    return planner, [coder], reviewer


async def run_meta(ctx: EditContext) -> EditResult:
    async with mcp_session() as session:
        guard = Guard(AGENT_ROOT, "coder", GUARD_DIR)
        planner, kept, reviewer = edit_roles(ctx, session, await kernel_tools(session), guard)
        try:
            if ctx.dry_run:
                for role in (planner, *kept, reviewer()):
                    role.context_fn(str(role.scratch))
                return EditResult(snapshot_id=await snapshot(session, {}),
                                  summary=f"dry run: roles and contexts built, model said {await ping()!r}")
            return EditResult(**await planner.run("Find the problem, have the coder fix it, and submit the result."))
        finally:
            for role in (planner, *kept):
                role.close()
            guard.remove()


def check_roles() -> None:
    """Builds every role without a model call."""
    for _, _, reviewer in (recipe_roles(None, None, []), edit_roles(None, None, [], None)):
        reviewer()
