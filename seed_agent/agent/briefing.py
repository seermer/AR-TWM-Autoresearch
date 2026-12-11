"""Each role's context as Markdown."""
from __future__ import annotations

from collections import Counter

LINEAGE_SHOWN = 10          # ancestors shown
SIBLINGS_SHOWN = 10         # siblings shown
TEXT_CHARS = 4000           # chars per quoted text
TOP_NODES = 5               # best nodes listed
GROUP_AXES = ("viewpoint",)     # groups in the group table
POINTER = "Exact data: /context/context.json. What each finished node left behind: /nodes/<node>/."


def _cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).replace("|", "/").replace("\n", " ")


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows])


def clip(text: str, limit: int = TEXT_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " ..."


TOOL_OUTPUT = ("every tool call's full output, one file per call named <role>-<tool>-<time>-<n>.txt; an attempt "
               "workspace under /nodes/<node>/attempts/ keeps its own tool_output folder")


def folders_section(folders: dict, scratch: str, kept: bool = False) -> str:
    """What each folder is for; `kept`: the scratch folder stays when the conversation ends."""
    end = "kept with /workspace" if kept else "removed when your conversation ends"
    folders = {**folders, "/workspace/tool_output": TOOL_OUTPUT,
               scratch: f"your scratch folder, for throwaway files; {end}"}
    return "## Folders\n\n" + "\n".join(f"- `{path}`: {what}" for path, what in folders.items())


def skill_section(skill: dict) -> str:
    if not skill:
        return ""
    return "## Target skill\n\nThe skill this run aims to improve.\n\n" + "\n".join(
        f"- {key}: {skill[key]}" for key in ("name", "sentence", "description") if skill.get(key))


def _pool(ctx) -> str:
    """The clip pool in one line."""
    parts = [f"{name}: " + ", ".join(f"{key} {n}" for key, n in (ctx.clip_pool_stats.get(by) or {}).items())
             for name, by in (("ingested by", "by_node"), ("sources", "by_source")) if ctx.clip_pool_stats.get(by)]
    return f"- Clip pool: {ctx.clip_pool_size} clips in the archive" + (f" ({'; '.join(parts)})" if parts else "")


def components_section(components: dict) -> str:
    return "- Components of this agent:\n" + "\n".join(f"  - {k}: {v}" for k, v in components.items())


# ---- improve_recipe: scores, data, data ideas ----

def metric_section(guide: dict) -> str:
    if not guide:
        return ""
    return ("## Metrics\n\nThe score is the weighted mean of these metrics. A dimension is the plain mean of its "
            "metrics and does not count toward the score.\n\n"
            + table(["metric", "dimension", "weight", "measures"],
                    [[name, g.get("dimension"), g.get("weight"), g.get("measures")] for name, g in guide.items()]))


def best_section(archive: dict) -> str:
    nodes = archive.get("nodes") or []
    if not nodes:
        return ""
    best = sorted((n for n in nodes if n.get("score") is not None), key=lambda n: -n["score"])[:TOP_NODES]
    return "\n\n".join([
        "## Archive",
        f"{len(nodes)} nodes, {archive.get('n_scored', len(best))} scored. The best {len(best)}:",
        table(["node", "parent", "score", "status", "data commit"],
              [[n["node_id"], n.get("parent_id"), n.get("score"), n.get("status"), n.get("data_commit")]
               for n in best])])


def _score_rows(nodes: list[dict], pick) -> list[list]:
    keys: list[str] = []
    for n in nodes:
        keys += [k for k in pick(n.get("aggregates") or {}) if k not in keys]
    return [[k, *[pick(n.get("aggregates") or {}).get(k) for n in nodes]] for k in keys]


def _groups(aggregates: dict) -> dict:
    """One row per group and dimension."""
    return {f"{axis}: {name} / {dimension}": value
            for axis, groups in (aggregates.get("groups") or {}).items() if axis in GROUP_AXES
            for name, dimensions in groups.items() for dimension, value in dimensions.items()}


def _data(n: dict) -> str:
    return "- Data: " + "; ".join(
        f"{name}: {d.get('clips')} clips, weight {d.get('weight')}"
        + (", from " + ", ".join(f"{s} x{k}" for s, k in d["sources"].items()) if d.get("sources") else "")
        for name, d in n["data"].items())


def data_node(n: dict) -> str:
    """An earlier node for the data roles."""
    lines = [f"### {n['node_id']}: {n.get('status')}, score {_cell(n.get('score'))}"]
    if n["node_id"] == "root":
        lines.append("- The root is the baseline: the model with no further fine-tuning.")
    if n.get("error"):
        lines.append(f"- Error: {clip(n['error'])}")
    if n.get("summary"):
        lines.append(f"- Summary: {clip(n['summary'])}")
    if n.get("data"):
        lines.append(_data(n))
        lines.append(f"- Data commit: {n.get('data_commit')}")
    if n.get("recipe"):
        lines.append("- Recipe: " + ", ".join(f"{k} {v}" for k, v in n["recipe"].items()))
    elif n.get("data"):
        lines.append("- Recipe: all values kept at their base values")
    return "\n".join(lines)


# ---- edit_self: code edits and how each run went ----

def status_section(archive: dict) -> str:
    nodes = archive.get("nodes") or []
    if not nodes:
        return ""
    counts = Counter(n.get("status") for n in nodes)
    return f"## Archive\n\n{len(nodes)} nodes: " + ", ".join(f"{status} {n}" for status, n in counts.most_common())


def phase_line(p: dict, node: str) -> str:
    """One phase attempt."""
    convs = ", ".join(f"{c['role']} {c['turns']} turns (/nodes/{node}/{c['transcript']})"
                      for c in p.get("conversations") or []) or "no conversation"
    return (f"- {p['phase']} attempt {p['attempt']}: {convs}; snapshots: {', '.join(p.get('snapshots') or []) or 'none'}; "
            f"result: {p.get('accepted') or 'none'}")


def _process(p: dict, node: str) -> list[str]:
    """How a node's run went."""
    lines = [phase_line(row, node) for row in p.get("phases") or []]
    if p.get("tools"):
        lines.append("- Kernel tool calls (errors): "
                     + ", ".join(f"{tool} {v['calls']} ({v['errors']})" for tool, v in p["tools"].items()))
    jobs = p.get("gpu_jobs") or {}
    if jobs.get("run"):
        lines.append(f"- GPU jobs: {jobs['run']} run, {jobs['failed']} failed")
    ingest = p.get("ingest") or {}
    if ingest.get("accepted") or ingest.get("rejected"):
        reasons = "".join(f"; {r['count']}x {clip(r['reason'], 200)}" for r in ingest.get("reasons") or [])
        lines.append(f"- Ingest: {ingest['accepted']} accepted, {ingest['rejected']} rejected{reasons}")
    failed = [a for a in p.get("attempts") or [] if a["outcome"] == "failed"]
    if failed:
        lines.append("- Failed attempts: " + ", ".join(f"{a['phase']} {a['attempt']} {a['outcome']}" for a in failed))
    continued = [str(a["attempt"]) for a in p.get("attempts") or [] if a["outcome"] == "continued"]
    if continued:
        lines.append("- improve_recipe attempts that submitted their work for a later phase: "
                     + ", ".join(continued))
    if p.get("gates"):
        lines.append("- Pre-training checks: " + ", ".join(f"{k} {v}" for k, v in p["gates"].items()))
    return lines


def edit_node(n: dict) -> str:
    """An earlier node for the edit roles."""
    lines = [f"### {n['node_id']}: {n.get('status')}"]
    if n.get("error"):
        lines.append(f"- Error: {clip(n['error'])}")
    if n.get("edit"):
        lines.append(f"- Summary: {clip(n['edit'].get('summary', ''))}")
    if n.get("code_diff_stats"):
        lines.append("- Code changed: " + ", ".join(f"{d['path']} (+{d['added']}/-{d['removed']})"
                                                    for d in n["code_diff_stats"]))
    return "\n".join(lines + _process(n.get("process") or {}, n["node_id"]))


# ---- sections shared by both phases ----

def lineage_section(lineage: list[dict], describe, scores: bool) -> str:
    if not lineage:
        return ""
    shown = lineage[-LINEAGE_SHOWN:]
    older = "" if len(shown) == len(lineage) else (
        f" Only the last {len(shown)} are described here; all of them are in /context/context.json and /nodes/.")
    parts = ["## Lineage", f"From the root to the parent: {len(lineage)} nodes, oldest first.{older}"]
    if scores:
        columns = shown if shown[0] is lineage[0] else [lineage[0], *shown]
        ids = [n["node_id"] for n in columns]
        parts += [
            "### Scores\n\n" + table(["", *ids], [["score", *[n.get("score") for n in columns]],
                                                  *_score_rows(columns, lambda a: a.get("dimensions") or {})]),
            "### Dimensions by group\n\n" + table(["", *ids], _score_rows(columns, _groups)),
            "### Metrics\n\n" + table(["", *ids], _score_rows(columns, lambda a: a.get("metrics") or {}))]
    return "\n\n".join([*parts, *[describe(n) for n in shown]])


def siblings_section(siblings: list[dict], describe, scores: bool) -> str:
    if not siblings:
        return ""
    shown = siblings[-SIBLINGS_SHOWN:]
    older = "" if len(shown) == len(siblings) else (
        f" Only the last {len(shown)} are described below; all of them are in /context/context.json and /nodes/.")
    header = ["node", "status", "score"] if scores else ["node", "status"]
    return "\n\n".join([
        "## Siblings",
        f"The parent's other children that have finished: {len(siblings)}, oldest first.{older}",
        table(header, [[n["node_id"], n.get("status"), n.get("score")][:len(header)] for n in siblings]),
        *[describe(n) for n in shown]])


def earlier_section(phases: list[dict]) -> str:
    """This node's earlier improve_recipe phases."""
    if not phases:
        return ""
    lines = ["## Earlier improve_recipe phases of this node",
             "Oldest first; each one's /workspace is at its path, read-only, without its staging. The clips they "
             "added are in the pool, and are trained only if the data commit trained at the end holds them. Each "
             "one's snapshot is the one its planner submitted: a later phase can build on it, or train it when it "
             "holds a data commit and a recipe."]
    for p in phases:
        snap, shown = p.get("snapshot"), "no data commit or recipe"
        if snap:
            recipe = ", ".join(f"{k} {v}" for k, v in (snap["recipe"] or {}).items()) or "all base values"
            shown = f"data commit {snap['data_commit']}, recipe {recipe}; rationale: {clip(snap['rationale'])}"
        lines.append("\n".join([f"### {p['path']}", f"- Summary: {clip(p['summary'])}",
                                f"- Clips added: {p['clips_ingested']}",
                                f"- Snapshot {p['snapshot_id']}: {shown}"]))
    return "\n\n".join(lines)


PHASE_END = ("- This phase ends when you call submit_result. With `train` false, you submit this phase's work, and "
             "the data commit of the snapshot you name is kept. A phase that continues from it starts new "
             "conversations with an empty /workspace, with this phase's files under /earlier/<n>/ and its summary in "
             "the context. It can train that snapshot as it is, when it holds a data commit and a recipe, or build "
             "on it. With `train` true, you name a "
             "snapshot an earlier phase submitted, and the node trains its data commit and recipe.")


def _node_and_recipe(ctx, scratch: str, kept: bool = False, more: tuple = ()) -> list[str]:
    """This node's facts for the data roles; `more`: further lines about this node."""
    guide = ctx.recipe_guide or {}
    keys = [[k, r.get("type"), f"{'>' if r.get('min_exclusive') else '>='} {r['min']:g}" if "min" in r else None,
             (guide.get(k) or {}).get("base"),
             ctx.parent_recipe.get(k), (guide.get(k) or {}).get("meaning")]
            for k, r in (ctx.tunable_rules or {}).items()]
    pairs = lambda allowed, sep: ", ".join(f"{a}{sep}{b}" for a, b in allowed)
    return [
        POINTER,
        "## This node\n\n" + "\n".join([
            f"- Node id: {ctx.node_id}",
            f"- Training GPUs: {ctx.n_gpus}",
            f"- Parent data commit: {ctx.parent_data_commit or 'none (the parent is the root)'}",
            _pool(ctx),
            f"- A data commit can hold any clips of kept data commits, from this node or any other, and at most "
            f"{ctx.new_clips_per_commit} clips that no kept commit holds yet. Each later phase of this node can add up "
            f"to {ctx.new_clips_per_commit} more this way.", *more]),
        earlier_section(ctx.earlier_phases),
        skill_section(ctx.target_skill),
        folders_section(ctx.folders, scratch, kept),
        "## Recipe\n\nTunable keys, with the base recipe's and the parent's values:\n\n"
        + table(["key", "type", "lower bound", "base", "parent", "meaning"], keys)
        + f"\n\nLoRA (rank/alpha): {pairs(ctx.lora_allowlist, '/')}. The full base recipe is `base_recipe` "
          f"in /context/context.json.",
        metric_section(ctx.metric_guide)]


def _join(sections) -> str:
    return "\n\n".join(s for s in sections if s)


def _earlier_nodes(ctx) -> list[str]:
    return [best_section(ctx.archive), siblings_section(ctx.siblings, data_node, scores=True),
            lineage_section(ctx.lineage, data_node, scores=True)]


def recipe_planner_context(ctx, scratch: str) -> str:
    return _join([*_node_and_recipe(ctx, scratch, more=(PHASE_END,)), *_earlier_nodes(ctx)])


def researcher_context(ctx, scratch: str) -> str:
    return _join([*_node_and_recipe(ctx, scratch, kept=True), *_earlier_nodes(ctx)])


def data_engineer_context(ctx, scratch: str) -> str:
    return _join(_node_and_recipe(ctx, scratch, kept=True))


def recipe_reviewer_context(ctx, scratch: str) -> str:
    return _join(_node_and_recipe(ctx, scratch))


def _this_agent(ctx, components: dict, scratch: str) -> list[str]:
    return [POINTER, f"## This agent\n\n{components_section(components)}", folders_section(ctx.folders, scratch)]


def edit_planner_context(ctx, components: dict, scratch: str) -> str:
    return _join([*_this_agent(ctx, components, scratch), status_section(ctx.archive),
                  siblings_section(ctx.siblings, edit_node, scores=False),
                  lineage_section(ctx.lineage, edit_node, scores=False)])


def coder_context(ctx, components: dict, scratch: str) -> str:
    return _join(_this_agent(ctx, components, scratch))


def edit_reviewer_context(ctx, components: dict, scratch: str) -> str:
    return _join(_this_agent(ctx, components, scratch))
