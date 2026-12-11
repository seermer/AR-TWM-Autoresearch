"""Select each new node's parent. `linear`: the last scored node. `tree`: a draw by score/subtree softmax with
spread-based temperature, size penalty, and uniform exploration."""
from __future__ import annotations

import bisect
import hashlib
import itertools
import math
import random
import statistics

from . import telemetry
from .archive.nodes import NodeStore, add_selection


def selection_method(cfg) -> str:
    method = cfg.get("selection.method")
    if method not in METHODS:
        raise ValueError(f"selection.method is {method!r}; allowed: {sorted(METHODS)}")
    return method


def candidates(nodes: list[dict], cfg) -> list[dict]:
    """The scored nodes, oldest first, each with its value and its probability P of being the next parent."""
    return METHODS[selection_method(cfg)][0](nodes, cfg)


def _linear(nodes: list[dict], cfg) -> list[dict]:
    rows = [{"node_id": n["node_id"], "score": n["score"], "value": n["score"], "P": 0.0}
            for n in nodes if n["status"] == "scored"]
    if not rows:
        raise ValueError("no scored node to select a parent from")
    rows[-1]["P"] = 1.0
    return rows


def _tree(nodes: list[dict], cfg) -> list[dict]:
    s = cfg.get("selection")
    decay, prior, share = float(s["decay"]), float(s["prior_weight"]), float(s["subtree_share"])
    kids: dict[str | None, list[dict]] = {}
    for n in nodes:
        kids.setdefault(n["parent_id"], []).append(n)
    rows = []
    for n in nodes:
        if n["status"] != "scored" or n["score"] is None:
            continue
        num, den, size = prior * n["score"], prior, 0.0
        frontier, k = [n["node_id"]], 0
        while frontier:
            k += 1
            nxt = []
            for pid in frontier:
                for child in kids.get(pid, []):
                    nxt.append(child["node_id"])
                    size += decay ** (k - 1)
                    if child["status"] == "scored" and child["score"] is not None:
                        num += decay ** k * child["score"]
                        den += decay ** k
            frontier = nxt
        mean = num / den
        rows.append({"node_id": n["node_id"], "score": n["score"], "subtree_mean": mean,
                     "value": (1 - share) * n["score"] + share * mean, "size": size,
                     "penalty": 1 / (1 + size / float(s["size_scale"]))})
    if not rows:
        raise ValueError("no scored node to select a parent from")
    if len(rows) == 1:
        rows[0].update(w=1.0, P=1.0)
        return rows
    values = [r["value"] for r in rows]
    # the 1e-12 guard keeps tau > 0 even if noise_floor is configured as 0 and all values tie
    tau = float(s["temperature"]) * max(statistics.pstdev(values), float(s["noise_floor"]), 1e-12)
    top = max(values)
    for r in rows:
        r["w"] = math.exp((r["value"] - top) / tau) * r["penalty"]
    total, eps = sum(r["w"] for r in rows), float(s["epsilon"])
    for r in rows:
        r["P"] = (1 - eps) * r["w"] / total + eps / len(rows)
    return rows


METHODS = {"linear": (_linear, "the last scored node"),
           "tree": (_tree, "a draw from the candidates' probabilities P")}


def selection_seed(run_id: str, child_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{run_id}:{child_id}".encode()).digest()[:4], "big")


def select_parent(conn, cfg, child_id: str, seed: int) -> str:
    rows = candidates(NodeStore(conn).all(), cfg)
    cumulative = list(itertools.accumulate(r["P"] for r in rows))
    draw = random.Random(seed).random()                              # random.choices with k=1, step by step
    chosen = rows[bisect.bisect(cumulative, draw * cumulative[-1], 0, len(rows) - 1)]["node_id"]
    telemetry.decision("node.select", {"child": child_id, "seed": seed, "draw": draw}, rows, chosen,
                       METHODS[selection_method(cfg)][1])
    add_selection(conn, child_id, chosen, seed, rows)
    return chosen


def update_values(conn, cfg) -> None:
    nodes = NodeStore(conn)
    for row in candidates(nodes.all(), cfg):
        nodes.set_fields(row["node_id"], subtree_value=row["value"])
