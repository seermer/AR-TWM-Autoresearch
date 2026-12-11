import math

import pytest

from ar_kernel.archive.db import open_db
from ar_kernel.archive.nodes import NodeStore
from ar_kernel.config import KernelConfig
from ar_kernel.selection import candidates, select_parent, selection_seed, update_values

CFG = KernelConfig(raw={"selection": {"method": "tree", "decay": 0.5, "prior_weight": 1.0, "subtree_share": 0.3,
                                      "size_scale": 4, "temperature": 2.0, "noise_floor": 4.4e-4,
                                      "epsilon": 0.2}}, repo_root=None)


LINEAR = KernelConfig(raw={"selection": {"method": "linear"}}, repo_root=None)


def node(nid, parent, status="scored", score=None):
    return {"node_id": nid, "parent_id": parent, "status": status, "score": score}


def by_id(rows):
    return {r["node_id"]: r for r in rows}


def roots(*scores):                       # independent candidates with no descendants
    return [node(f"r{i}", None, score=s) for i, s in enumerate(scores)]


def test_single_candidate_is_chosen_with_certainty():
    assert [(r["node_id"], r["P"]) for r in candidates([node("root", None, score=0.78)], CFG)] == [("root", 1.0)]


def test_probabilities_sum_to_one():
    tree = [node("root", None, score=0.78), node("a", "root", score=0.80), node("b", "root", score=0.70),
            node("c", "a", score=0.82)]
    assert math.isclose(sum(r["P"] for r in candidates(tree, CFG)), 1.0)


def test_worked_example_is_not_too_sharp():
    ps = [r["P"] for r in candidates(roots(0.78, 0.79, 0.80, 0.83), CFG)]
    assert ps == pytest.approx([0.152, 0.184, 0.225, 0.440], abs=2e-3)


def test_probabilities_are_continuous_in_scores():
    before = candidates(roots(0.78, 0.79, 0.80, 0.83), CFG)[2]["P"]
    after = candidates(roots(0.78, 0.79, 0.80001, 0.83), CFG)[2]["P"]
    assert 0 < after - before < 1e-3


def test_values_within_the_noise_floor_are_near_uniform():
    ps = [r["P"] for r in candidates(roots(0.7500, 0.7502, 0.7503), CFG)]
    assert max(ps) / min(ps) < 1.5


def test_one_outlier_child_is_not_catastrophic():
    rows = by_id(candidates([node("a", None, score=0.80), node("a1", "a", score=0.40)], CFG))
    assert rows["a"]["value"] == pytest.approx(0.7 * 0.80 + 0.3 * (0.80 + 0.5 * 0.40) / 1.5)   # 0.76


def test_own_score_matters_more_than_the_subtree():
    tree = [node("a", None, score=0.80), node("a1", "a", score=0.70),
            node("b", None, score=0.76), node("b1", "b", score=0.86)]
    rows = by_id(candidates(tree, CFG))
    assert rows["a"]["value"] > rows["b"]["value"]


def test_large_subtree_is_down_weighted():
    tree = [node("a", None, score=0.8), node("b", None, score=0.8),
            *[node(f"a{i}", "a", score=0.8) for i in range(4)]]
    rows = by_id(candidates(tree, CFG))
    assert rows["a"]["value"] == pytest.approx(rows["b"]["value"])
    assert rows["a"]["w"] / rows["b"]["w"] == pytest.approx(0.5)              # size 4, scale 4


def test_failed_children_count_in_size_but_not_the_mean():
    tree = [node("a", None, score=0.8), node("a1", "a", status="invalid_code"),
            node("a2", "a", status="train_failed")]
    (row,) = candidates(tree, CFG)
    assert row["value"] == pytest.approx(0.8) and row["size"] == 2 and row["penalty"] == pytest.approx(2 / 3)


def test_select_parent_is_seeded_and_recorded(tmp_path):
    conn = open_db(tmp_path)
    nodes = NodeStore(conn)
    for nid, parent, score in (("root", None, 0.7), ("n1", "root", 0.8), ("n2", "root", 0.6)):
        nodes.create(nid, parent, 0 if parent is None else 1)
        nodes.record_score(nid, score, ["m"], {"m": score})
    seed = selection_seed("run1", "n3")
    first = select_parent(conn, CFG, "n3", seed)
    assert all(select_parent(conn, CFG, "n3", seed) == first for _ in range(5))
    row = conn.execute("SELECT * FROM selection_events ORDER BY id LIMIT 1").fetchone()
    assert (row["child_id"], row["chosen"], row["seed"]) == ("n3", first, seed)
    assert conn.execute("SELECT COUNT(*) FROM selection_events").fetchone()[0] == 6


def test_update_values_writes_the_value(tmp_path):
    conn = open_db(tmp_path)
    nodes = NodeStore(conn)
    nodes.create("root", None, 0), nodes.record_score("root", 0.7, ["m"], {"m": 0.7})
    nodes.create("n1", "root", 1), nodes.record_score("n1", 0.9, ["m"], {"m": 0.9})
    update_values(conn, CFG)
    assert nodes.get("root")["subtree_value"] == pytest.approx(0.7 * 0.7 + 0.3 * (0.7 + 0.45) / 1.5)
    assert nodes.get("n1")["subtree_value"] == pytest.approx(0.9)


import random
from collections import Counter


def chain(scores):
    return [node(f"n{i}", None if i == 0 else f"n{i-1}", score=s) for i, s in enumerate(scores)]


def test_truly_better_node_beats_uniform_in_a_chain():
    ps = [r["P"] for r in candidates(chain([0.787, 0.807, 0.787, 0.787, 0.787, 0.787]), CFG)]
    assert ps[1] == max(ps) and ps[1] > 2 * (1 / 6)


def test_pure_noise_does_not_strongly_prefer_the_newest():
    rng, newest = random.Random(0), 0.0
    for _ in range(500):
        newest += candidates(chain([0.79 + rng.gauss(0, 0.008) for _ in range(6)]), CFG)[-1]["P"]
    assert newest / 500 < 0.24                  # measured 0.206; uniform would be 0.167


def test_draw_frequencies_follow_the_recorded_probabilities(tmp_path):
    conn = open_db(tmp_path)
    nodes = NodeStore(conn)
    for i, score in enumerate((0.7871, 0.7945, 0.7917, 0.7907)):
        nid = "root" if i == 0 else f"n{i}"
        nodes.create(nid, None if i == 0 else ("root" if i == 1 else f"n{i-1}"), i)
        nodes.record_score(nid, score, ["m"], {"m": score})
    expected = {r["node_id"]: r["P"] for r in candidates(NodeStore(conn).all(), CFG)}
    picks = Counter(select_parent(conn, CFG, f"c{seed}", seed) for seed in range(4000))
    for nid, p in expected.items():
        assert abs(picks[nid] / 4000 - p) < 0.03


def test_all_scores_equal_gives_a_valid_distribution():
    ps = [r["P"] for r in candidates(chain([0.79] * 6), CFG)]
    assert math.isclose(sum(ps), 1.0) and min(ps) > 0


def test_linear_takes_the_last_scored_node_even_when_it_scored_lower():
    tree = [node("root", None, score=0.7), node("n1", "root", score=0.9), node("n2", "n1", score=0.6),
            node("n3", "n2", status="invalid_code"), node("n4", "n2", status="running")]
    assert {r["node_id"]: r["P"] for r in candidates(tree, LINEAR)} == {"root": 0.0, "n1": 0.0, "n2": 1.0}


def test_linear_needs_a_scored_node():
    with pytest.raises(ValueError, match="no scored node"):
        candidates([node("root", None, status="running")], LINEAR)


def test_linear_select_parent_ignores_the_seed_and_updates_values(tmp_path):
    conn = open_db(tmp_path)
    nodes = NodeStore(conn)
    for nid, parent, score in (("root", None, 0.7), ("n1", "root", 0.8), ("n2", "n1", 0.6)):
        nodes.create(nid, parent, 0)
        nodes.record_score(nid, score, ["m"], {"m": score})
    assert {select_parent(conn, LINEAR, "n3", seed) for seed in range(50)} == {"n2"}
    update_values(conn, LINEAR)
    assert nodes.get("n1")["subtree_value"] == 0.8


@pytest.mark.parametrize("selection", [{}, {"method": "dgm"}])
def test_a_missing_or_unknown_method_raises(selection):
    with pytest.raises(ValueError, match="selection.method"):
        candidates([node("root", None, score=0.7)], KernelConfig(raw={"selection": selection}, repo_root=None))
