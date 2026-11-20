"""snapshot: the kernel's record of a phase's work, per (node, phase, attempt)."""
from __future__ import annotations

import json
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Annotated, Any, Callable

from mcp.server.mcpserver import Context
from pydantic import Field

from .. import fs
from ..archive.activity import add_activity
from ..vcs.agents_repo import CheckoutError
from .context import to_container
from .server import ToolError

DESCRIPTION = ("Store the work as it is now as an immutable snapshot and return its id. A result names "
               "the snapshot it hands back by this id (snapshot_id); later changes cannot alter a snapshot. In "
               "edit_self it takes no arguments and records the /agent tree. In improve_recipe it takes "
               "data_commit, recipe, and rationale, all three or none; with none, the snapshot records that there "
               "is no result.")

CODE_DESCRIPTION = ("edit_self: copy the code of a snapshot of this phase into a new folder and return its path. "
                    "Every call makes a new folder, so nothing in it is shared or overwritten. The folder is not "
                    "/agent: a change made there is in no snapshot.")


def folder(run_dir: Path, node: str, phase: str, attempt: int) -> Path:
    return Path(run_dir) / "snapshots" / node / f"{phase}-{attempt}"


def ref_prefix(node: str, phase: str, attempt: int) -> str:
    return f"refs/snapshots/{node}/{phase}-{attempt}/"


def clear(run_dir: Path, repo, node: str, phase: str, attempt: int) -> None:
    """Removes the attempt's snapshots from an earlier run."""
    fs.rmtree(folder(run_dir, node, phase, attempt))
    repo.delete_refs(ref_prefix(node, phase, attempt))


def recipe_snapshot(run_dir: Path, node: str, phase: str, attempt: int, snapshot_id: str) -> dict | None:
    """The stored body, or None when this attempt has no such snapshot."""
    path = folder(run_dir, node, phase, attempt) / f"{snapshot_id}.json"
    if not snapshot_id.isalnum() or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def edit_snapshot(repo, node: str, phase: str, attempt: int, snapshot_id: str) -> str | None:
    """The commit, or None when this attempt has no such snapshot."""
    return repo.resolve(ref_prefix(node, phase, attempt) + snapshot_id) if snapshot_id.isalnum() else None


class SnapshotStore:
    """`usable(data_commit)` raises ToolError for a commit a snapshot may not name. `gate(caller, recipe,
    data_commit)` -> findings, and `verify(caller, commit)` -> ContractReport, check a snapshot before it is stored;
    None (the contract's smoke runs) checks nothing."""

    def __init__(self, run_dir: Path, repo, usable: Callable[[str], Any], gate=None, verify=None) -> None:
        self.run_dir, self.repo, self.usable = Path(run_dir), repo, usable
        self.gate, self.verify = gate, verify
        self._verifying = threading.Lock()        # one contract check at a time: they share its work folder

    def take(self, caller, data_commit: str | None, recipe: dict | None, rationale: str | None) -> dict:
        given = [v is not None for v in (data_commit, recipe, rationale)]
        if caller.agent_host is not None:
            if any(given):
                raise ToolError("in edit_self, snapshot takes no arguments: it records the /agent tree as it is now")
            try:
                sha = self.repo.commit_tree(caller.agent_host, caller.base_commit,
                                            f"{caller.node} {caller.phase} attempt {caller.attempt} snapshot")
            except subprocess.CalledProcessError as exc:
                raise ToolError(f"cannot commit the /agent tree: {exc.stderr.decode(errors='replace')}") from exc
            if self.verify is not None:
                with self._verifying:
                    record = self.verify(caller, sha).to_record()
                if not record["ok"]:
                    raise ToolError(f"the contract check refused this snapshot at step {record['failed_step']}:\n"
                                    f"{record['detail'][-6000:]}")
            self.repo.set_ref(ref_prefix(caller.node, caller.phase, caller.attempt) + sha, sha, push=False)
            return {"snapshot_id": sha}
        if any(given) and not all(given):
            raise ToolError("give data_commit, recipe, and rationale together, or none of them")
        if all(given):
            self.usable(data_commit)
            try:
                rationale.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ToolError(f"rationale is not valid UTF-8 text: {exc}") from exc
            failures = self.gate(caller, recipe, data_commit) if self.gate is not None else []
            if failures:
                raise ToolError("the recipe check refused this snapshot:\n" + "\n".join(failures))
        body = {"has_result": all(given), "data_commit": data_commit, "recipe": recipe, "rationale": rationale}
        snapshot_id = uuid.uuid4().hex
        path = folder(self.run_dir, caller.node, caller.phase, caller.attempt)
        fs.mkdir(path)
        fs.write_text(path / f"{snapshot_id}.json", json.dumps(body, indent=1))
        return {"snapshot_id": snapshot_id}

    def code(self, caller, snapshot_id: str) -> dict:
        """A new folder with the code of an edit_self snapshot of the caller's attempt."""
        if caller.agent_host is None:
            raise ToolError("snapshot_code is for edit_self: a snapshot of this phase holds no code")
        commit = edit_snapshot(self.repo, caller.node, caller.phase, caller.attempt, snapshot_id)
        if commit is None:
            raise ToolError(f"{snapshot_id} is not a snapshot of this phase: give an id the snapshot tool returned")
        dest = Path(caller.staging_host) / "snapshots" / f"{commit[:12]}-{uuid.uuid4().hex[:8]}"
        try:
            self.repo.checkout(commit, dest)
        except CheckoutError as exc:
            fs.rmtree(dest)
            raise ToolError(str(exc)) from exc
        return {"path": to_container(caller, dest)}


def register_snapshot_tool(mcp, kit, store: SnapshotStore) -> None:
    @mcp.tool(name="snapshot", description=DESCRIPTION)
    async def snapshot(
            ctx: Context,
            data_commit: Annotated[str | None, Field(description="improve_recipe: the data commit id to train on")] = None,
            recipe: Annotated[dict[str, Any] | None, Field(description="improve_recipe: tunable key -> value")] = None,
            # str alone: the MCP server parses a string that holds JSON into JSON for any other type
            rationale: Annotated[str, Field(description="improve_recipe: why the recipe and data are as they are")] = "") -> dict:
        rationale = rationale or None
        args = {k: v for k, v in dict(data_commit=data_commit, recipe=recipe, rationale=rationale).items()
                if v is not None}
        def take(caller) -> dict:
            out = store.take(caller, data_commit, recipe, rationale)
            add_activity(store.run_dir, node=caller.node, phase=caller.phase, attempt=caller.attempt,
                         kind="snapshot", name=out["snapshot_id"])
            return out
        return await kit.call(ctx, "snapshot", args, take)

    @mcp.tool(name="snapshot_code", description=CODE_DESCRIPTION)
    async def snapshot_code(
            ctx: Context,
            snapshot_id: Annotated[str, Field(description="the id the snapshot tool returned")]) -> dict:
        return await kit.call(ctx, "snapshot_code", {"snapshot_id": snapshot_id},
                              lambda caller: store.code(caller, snapshot_id))
