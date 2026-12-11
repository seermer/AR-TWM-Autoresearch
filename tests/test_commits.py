import json

import numpy as np
import pytest
from ar_kernel.archive.commits import BadClips, CommitStore, CommitError
from ar_kernel.archive.db import open_db
from ar_kernel.config import KernelConfig
from ar_kernel.data.ingest import Candidate, Ingestor
from ar_kernel.data.probe import probe_video
from conftest import DERIVED, NAMED, staged_clip

CFG = KernelConfig.load()

@pytest.fixture
def store(tmp_path):
    conn = open_db(tmp_path)
    ing = Ingestor(CFG, tmp_path, conn)
    ids = []
    for name, seconds in (("a", 4.0), ("b", 5.0)):
        video, annotation, pose = staged_clip(tmp_path / "staging" / name, seconds)
        ids.append(ing.ingest([Candidate(video=video, annotation=annotation, pose=pose, derived_from=DERIVED,
                                         named=NAMED)],
                              node_id="n1", attempt=1)[0].clip_id)
    return CommitStore(conn, ing.blobs, ing.clips), ids, tmp_path

def _commit(cs, *args, **kwargs) -> str:
    return cs.commit(*args, **kwargs)[0]

def test_commits_are_numbered_in_order_and_identical_content_gets_a_new_id(store):
    cs, ids, _ = store
    datasets = {"cam": {"weight": 1.0, "clips": ids}}
    assert [_commit(cs, datasets, "initial", node_id="n1", attempt=1) for _ in range(2)] == ["dc1", "dc2"]
    assert cs.get("dc2")["status"] == "draft"

def test_a_number_is_not_reused_after_the_newest_commit_is_removed(store):
    cs, ids, _ = store
    _commit(cs, _cam(ids), "first", node_id="n1", attempt=1)
    _commit(cs, _cam(ids), "second", node_id="n1", attempt=2)
    assert cs.remove("n1", 2) == 1
    assert _commit(cs, _cam(ids), "third", node_id="n1", attempt=2) == "dc3"

def test_clip_ingested_by_another_branch_is_selectable(store):
    cs, ids, _ = store
    commit = _commit(cs, {"cam": {"weight": 1.0, "clips": [ids[1]]}}, "cross", node_id="n9")
    assert cs.manifest(commit)["datasets"]["cam"]["clips"] == [ids[1]]

def test_bad_clips_are_named_all_at_once(store):
    cs, ids, _ = store
    with pytest.raises(BadClips) as refused:
        _commit(cs, {"cam": {"weight": 1.0, "clips": [*ids, "nope", ids[0]]}}, "bad", node_id="n1")
    bad = refused.value.bad                     # by place in the list
    assert refused.value.dataset == "cam" and sorted(bad) == [len(ids), len(ids) + 1]
    assert bad[len(ids)] == "unknown clip" and "more than once" in bad[len(ids) + 1]
    assert "clip nope: unknown clip" in str(refused.value)

def test_builtin_dataset_name_is_rejected(store):
    cs, ids, _ = store
    with pytest.raises(CommitError, match="built-in"):
        _commit(cs, {"spatialvid_hq": {"weight": 1.0, "clips": ids}}, "bad", node_id="n1")

def test_materialize_builds_hardlinked_standard_roots(store):
    cs, ids, tmp_path = store
    commit = _commit(cs, {"cam": {"weight": 1.0, "clips": ids}}, "v", node_id="n1")
    roots = cs.materialize(commit, tmp_path / "view")
    root = roots["cam"]
    assert sorted(p.name for p in (root / "videos").iterdir()) == sorted(f"{c}.mp4" for c in ids)
    assert (root / "captions" / f"{ids[0]}.json").exists()
    assert (root / "poses" / f"{ids[0]}.npz").exists()
    assert (root / "videos" / f"{ids[0]}.mp4").stat().st_nlink >= 2  # hardlink, not a copy

def test_the_trained_view_pads_the_start_of_a_clip_whose_first_turn_is_too_short_and_reuses_the_pad(store):
    cs, ids, tmp_path = store
    ing = Ingestor(CFG, tmp_path, cs.conn)
    turns = [{"start_s": 0.0, "perspective": "first_person"},
             {"start_s": 1.0, "event": "A fox runs in.", "perspective": "first_person"}]
    video, annotation, pose = staged_clip(tmp_path / "staging" / "short", 4.0, turns=turns)
    [result] = ing.ingest([Candidate(video=video, annotation=annotation, pose=pose, derived_from=DERIVED, named=NAMED)],
                          node_id="n1", attempt=1)
    assert result.accepted, result.reasons
    short = result.clip_id
    commit = _commit(cs, _cam([ids[0], short]), "v", node_id="n1")
    stored = cs.materialize(commit, tmp_path / "view")["cam"]
    assert (stored / "videos" / f"{short}.mp4").samefile(cs.blobs.path(cs.clips.get(short)["video_digest"], "video"))
    root = cs.materialize(commit, tmp_path / "trained_view", trained=True)["cam"]
    pad = 41                                    # 30 fps frames until turn 2 starts at frame 57 of 24 fps
    assert probe_video(root / "videos" / f"{short}.mp4").frames == 120 + pad
    with np.load(root / "poses" / f"{short}.npz") as poses:
        assert len(poses["cam_c2w"]) == 120 + pad and np.array_equal(poses["cam_c2w"][0], poses["cam_c2w"][pad])
    segments = json.loads((root / "captions" / f"{short}.json").read_text())["segments"]
    assert round(segments[1]["time_range_s"][0] * 24) == 57
    assert probe_video(cs.blobs.path(cs.clips.get(short)["video_digest"], "video")).frames == 120     # the pool's copy
    assert (root / "videos" / f"{ids[0]}.mp4").samefile(cs.blobs.path(cs.clips.get(ids[0])["video_digest"], "video"))
    again = cs.materialize(_commit(cs, _cam([short]), "w", node_id="n1"), tmp_path / "trained2", trained=True)["cam"]
    assert (again / "videos" / f"{short}.mp4").samefile(root / "videos" / f"{short}.mp4")      # built once


def test_without_padding_training_reads_the_clip_as_stored_and_skips_its_short_first_turn(store):
    """train.pad_short_first_turn false: the trained view holds the stored clip, the training config asks
    WorldModel to skip a too-short first turn, and WorldModel's checker accepts the clip under it."""
    import dataclasses
    import yaml
    from ar_kernel.archive.commits import trained_view
    from ar_kernel.data.checker import check_clip
    from ar_kernel.train.gate import resolve_config
    cs, ids, tmp_path = store
    short = _short_clip(cs, tmp_path)
    commit = _commit(cs, _cam([ids[0], short]), "v", node_id="n1")
    raw = {**CFG.raw, "train": {**CFG.raw["train"], "pad_short_first_turn": False}}
    cfg = dataclasses.replace(CFG, raw=raw)
    out = tmp_path / "nodes" / "n1" / "attempts" / "improve_recipe-1"
    resolved = resolve_config(cfg, cs, tmp_path, {}, commit, "n1", out)
    root = trained_view(tmp_path, out) / "cam"
    assert (root / "videos" / f"{short}.mp4").samefile(cs.blobs.path(cs.clips.get(short)["video_digest"], "video"))
    assert yaml.safe_load(resolved.read_text())["data"]["skip_short_first_prompt"] is True
    assert check_clip(cfg, root, resolved)["ok"]
    padded = resolve_config(CFG, cs, tmp_path, {}, commit, "n1", out)
    assert "skip_short_first_prompt" not in yaml.safe_load(padded.read_text())["data"]
    assert probe_video(root / "videos" / f"{short}.mp4").frames == 120 + 41


def _short_clip(cs, tmp_path, name="short", intrinsics_per_frame=False):
    ing = Ingestor(CFG, tmp_path, cs.conn)
    turns = [{"start_s": 0.0, "perspective": "first_person"},
             {"start_s": 1.0, "event": "A fox runs in.", "perspective": "first_person"}]
    video, annotation, pose = staged_clip(tmp_path / "staging" / name, 4.0, turns=turns)
    if intrinsics_per_frame:
        with np.load(pose) as arrays:
            c2w, k = arrays["cam_c2w"], arrays["intrinsics"]
        np.savez(pose, cam_c2w=c2w, intrinsics=np.repeat(k[None], len(c2w), axis=0))
    [result] = ing.ingest([Candidate(video=video, annotation=annotation, pose=pose, derived_from=DERIVED, named=NAMED)],
                          node_id="n1", attempt=1)
    assert result.accepted, result.reasons
    return result.clip_id


def test_the_trained_view_pads_per_frame_intrinsics_with_the_first_frames(store):
    cs, _, tmp_path = store
    short = _short_clip(cs, tmp_path, intrinsics_per_frame=True)
    root = cs.materialize(_commit(cs, _cam([short]), "v", node_id="n1"), tmp_path / "trained", trained=True)["cam"]
    with np.load(root / "poses" / f"{short}.npz") as poses:
        k = poses["intrinsics"]
    assert k.shape == (120 + 41, 3, 3) and np.array_equal(k[0], k[41])


def test_a_failed_pad_leaves_no_partial_folder(store, monkeypatch):
    cs, _, tmp_path = store
    short = _short_clip(cs, tmp_path)
    commit = _commit(cs, _cam([short]), "v", node_id="n1")
    def broken(video, pose, annotation, fps, out):
        out.mkdir(parents=True)
        (out / "video.mp4").write_bytes(b"partial")
        raise OSError("ffmpeg died")
    monkeypatch.setattr("ar_kernel.archive.commits.pad_start", broken)
    with pytest.raises(OSError, match="ffmpeg died"):
        cs.materialize(commit, tmp_path / "trained", trained=True)
    assert not list((tmp_path / "cache" / "padded").iterdir())


def test_a_pad_another_view_built_first_is_used(store, monkeypatch):
    from ar_kernel.data import padding
    cs, _, tmp_path = store
    short = _short_clip(cs, tmp_path)
    commit = _commit(cs, _cam([short]), "v", node_id="n1")
    def racing(video, pose, annotation, fps, out):
        padding.pad_start(video, pose, annotation, fps, out.parent / short)       # the other view wins
        return padding.pad_start(video, pose, annotation, fps, out)
    monkeypatch.setattr("ar_kernel.archive.commits.pad_start", racing)
    root = cs.materialize(commit, tmp_path / "trained", trained=True)["cam"]
    assert (root / "videos" / f"{short}.mp4").samefile(tmp_path / "cache" / "padded" / short / "video.mp4")
    assert [p.name for p in (tmp_path / "cache" / "padded").iterdir()] == [short]


def _cam(ids):
    return {"cam": {"weight": 1.0, "clips": list(ids)}}


def test_rematerializing_a_smaller_commit_removes_stale_clips(store):
    """A gate retry reuses node_dir/view. A clip dropped between
    attempts must not survive in the view, or the node trains on data its
    recorded commit does not contain -- the loader lists videos/ directly."""
    cs, ids, tmp = store
    big = _commit(cs, _cam(ids), "both clips", node_id="n1")
    small = _commit(cs, _cam(ids[:1]), "one clip", node_id="n1")
    view = tmp / "node" / "view"
    cs.materialize(big, view)
    assert len(list((view / "cam" / "videos").iterdir())) == 2
    cs.materialize(small, view)
    videos = sorted(p.name for p in (view / "cam" / "videos").iterdir())
    assert videos == [f"{ids[0]}.mp4"]
    assert sorted(p.name for p in (view / "cam" / "captions").iterdir()) == [f"{ids[0]}.json"]


def test_rematerializing_drops_a_dataset_absent_from_the_new_commit(store):
    cs, ids, tmp = store
    two = _commit(cs, {**_cam(ids), "cam2": _cam(ids[1:])["cam"]}, "two sets", node_id="n1")
    one = _commit(cs, _cam(ids), "one set", node_id="n1")
    view = tmp / "node" / "view"
    cs.materialize(two, view)
    cs.materialize(one, view)
    assert sorted(p.name for p in view.iterdir() if not p.name.startswith(".")) == ["cam"]


def test_materialize_refuses_to_replace_a_directory_it_did_not_build(store):
    """The replace step deletes the old destination, so it must never touch a
    directory that is not a kernel-built view."""
    cs, ids, tmp = store
    precious = tmp / "precious"
    precious.mkdir()
    (precious / "keep.txt").write_text("do not delete")
    with pytest.raises(CommitError, match="not a kernel-built view"):
        cs.materialize(_commit(cs, _cam(ids), "x", node_id="n1"), precious)
    assert (precious / "keep.txt").read_text() == "do not delete"


def test_rematerialize_leaves_blobs_intact(store):
    """Removing the old view unlinks hardlinks only; the blob store keeps its copy."""
    cs, ids, tmp = store
    view = tmp / "node" / "view"
    cs.materialize(_commit(cs, _cam(ids), "both", node_id="n1"), view)
    cs.materialize(_commit(cs, _cam(ids[:1]), "one", node_id="n1"), view)
    clip = cs.clips.get(ids[1])
    assert cs.blobs.path(clip["video_digest"], "video").exists()


def test_duplicate_clip_in_a_dataset_is_rejected(store):
    """A clip listed twice would inflate the clips-vs-GPUs count the gate checks
    and silently reweight sampling. Upsampling is what dataset weights are for."""
    cs, ids, _ = store
    with pytest.raises(CommitError, match="more than once"):
        _commit(cs, _cam([ids[0], ids[0], ids[1]]), "dup", node_id="n1")


@pytest.mark.parametrize("weight", [float("inf"), float("nan"), "heavy"])
def test_non_finite_or_non_numeric_weight_is_rejected(store, weight):
    """Weight inf passed validation, then steps_per_epoch raised
    'cannot convert float NaN to integer' inside the gate."""
    cs, ids, _ = store
    with pytest.raises(CommitError, match="weight"):
        _commit(cs, {"cam": {**_cam(ids)["cam"], "weight": weight}}, "w", node_id="n1")


def test_commit_with_no_enabled_dataset_is_rejected(store):
    """All-zero weights left steps_per_epoch taking max() of nothing."""
    cs, ids, _ = store
    with pytest.raises(CommitError, match="no dataset"):
        _commit(cs, {"cam": {**_cam(ids)["cam"], "weight": 0.0}}, "off", node_id="n1")
