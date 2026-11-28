import pytest
from ar_kernel.archive.db import open_db
from ar_kernel.config import KernelConfig
from ar_kernel.data.annotation import THIRD_PERSON_VIEW, caption_file
from ar_kernel.data.ingest import Candidate, Ingestor
from conftest import DERIVED, NAMED, make_mp4, staged_clip, write_poses

CFG = KernelConfig.load()
FP, TP = "first_person", "third_person"

def _ingestor(tmp_path):
    return Ingestor(CFG, tmp_path, open_db(tmp_path))

def _candidate(tmp_path, name="c1", seconds=4.0, fps=30, width=960, height=544, turns=None):
    video, annotation, pose = staged_clip(tmp_path / "staging" / name, seconds, fps, width, height, turns)
    return Candidate(video=video, annotation=annotation, pose=pose, derived_from=dict(DERIVED), named=NAMED)

def test_accepted_clip_is_recorded_and_stores_its_own_copy(tmp_path):
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path)
    (cand.video.parent / "keep.mp4").hardlink_to(cand.video)        # the agent keeps a second name for the file
    original = cand.video.read_bytes()
    [result] = ing.ingest([cand], node_id="n1", attempt=1)
    assert result.accepted, result.reasons
    clip = ing.clips.get(result.clip_id)
    assert clip["derived_from"] == DERIVED and clip["ingested_by"] == "n1"
    # the staged files are left alone, and the stored clip is no longer the agent's file
    assert cand.video.exists() and cand.annotation.exists() and cand.pose.exists()
    (cand.video.parent / "keep.mp4").write_bytes(b"rewritten after every check passed")
    blob = ing.blobs.path(clip["video_digest"], "video")
    assert blob.read_bytes() == original and blob.stat().st_nlink == 1
    assert not list((tmp_path / "quarantine").iterdir())


def test_a_staged_folder_swapped_for_a_link_reaches_nothing_outside_staging(tmp_path, tmp_path_factory):
    """The agent's container runs while the kernel checks: it can rename the folder it staged and put
    a link to a host folder in its place. The kernel then read, and on a rejection wrote, through it."""
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, "d")
    outside = tmp_path_factory.mktemp("host")
    for f in (cand.video, cand.annotation, cand.pose):
        (outside / f.name).write_bytes(f.read_bytes())
    before = {p.name: p.read_bytes() for p in outside.iterdir()}
    cand.video.parent.rename(tmp_path / "staging" / "d.real")
    (tmp_path / "staging" / "d").symlink_to(outside)                 # staging/d/v.mp4 is now a host file
    # swapped after the up-front path check: the copy into quarantine refuses the file it opened
    with pytest.raises(OSError, match="changed while it was being read"):
        ing._take(cand.video, tmp_path / "taken.mp4")
    # swapped before it: the candidate is rejected
    [result] = ing.ingest([cand], node_id="n1", attempt=1)
    assert not result.accepted and "outside the staging directory" in result.reasons[0]
    assert {p.name: p.read_bytes() for p in outside.iterdir()} == before      # nothing written or removed there
    assert not ing.clips.all() and not (tmp_path / "taken.mp4").exists()

def test_duplicate_content_yields_the_same_clip_id(tmp_path):
    ing = _ingestor(tmp_path)
    [first] = ing.ingest([_candidate(tmp_path, "a")], node_id="n1", attempt=1)
    [second] = ing.ingest([_candidate(tmp_path, "b")], node_id="n2", attempt=1)
    assert first.clip_id == second.clip_id
    assert len(ing.clips.all()) == 1

def test_only_960x544_is_taken(tmp_path):
    ing = _ingestor(tmp_path)
    [result] = ing.ingest([_candidate(tmp_path, width=1280, height=720)], node_id="n1", attempt=1)
    assert result.accepted is False
    assert any("1280x720" in r and "960x544 only" in r and "resize" in r for r in result.reasons)

def test_a_clip_too_short_to_train_is_rejected_in_seconds(tmp_path):
    ing = _ingestor(tmp_path)
    [result] = ing.ingest([_candidate(tmp_path, seconds=1.0)], node_id="n1", attempt=1)
    assert result.accepted is False
    [reason] = result.reasons
    assert reason.startswith("the video lasts 1.00 s at 24 fps (30 frames at 30.00 fps)") and "at least 2.4 s" in reason
    assert "window" not in reason

@pytest.mark.parametrize("derived_from", [{}, {"kind": "rollout", "name": "x"}, {"kind": "model"}, "ltx"])
def test_derived_from_needs_a_listed_kind_and_a_name(tmp_path, derived_from):
    ing = _ingestor(tmp_path)
    candidate = _candidate(tmp_path)
    candidate.derived_from = derived_from
    [result] = ing.ingest([candidate], node_id="n1", attempt=1)
    assert result.accepted is False and any("derived_from" in r for r in result.reasons)

def test_candidate_outside_run_dir_is_rejected(tmp_path, tmp_path_factory):
    ing = _ingestor(tmp_path)
    outside = tmp_path_factory.mktemp("outside")
    video, annotation, pose = staged_clip(outside)
    candidate = Candidate(video=video, annotation=annotation, pose=pose, derived_from=DERIVED, named=NAMED)
    [result] = ing.ingest([candidate], node_id="n1", attempt=1)
    assert result.accepted is False
    assert any("outside the staging directory" in r for r in result.reasons)
    assert video.exists() and annotation.exists() and pose.exists()


def test_candidate_inside_run_dir_but_outside_staging_is_rejected(tmp_path):
    """The guard accepts only staging/, not a blob in store/ or a hardlink in another node's view."""
    ing = _ingestor(tmp_path)
    elsewhere = tmp_path / "nodes" / "n7" / "view" / "cam"
    video, annotation, pose = staged_clip(elsewhere)
    result = ing.ingest([Candidate(video=video, annotation=annotation, pose=pose, derived_from=DERIVED, named=NAMED)],
                        node_id="n1", attempt=1)[0]
    assert not result.accepted
    assert any("staging" in r for r in result.reasons)
    assert video.exists() and annotation.exists() and pose.exists()


def test_swapping_the_staged_file_mid_check_cannot_change_what_is_stored(tmp_path):
    """Checks read candidate.video, then blobs.put re-read it later.
    An agent process could swap the staged file after the leakage check and land
    unchecked bytes in the store. Files are now quarantined before any check."""
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, "swap")
    original = cand.video.read_bytes()
    staged_path = cand.video
    real_check = ing.leakage.check

    def swap_then_check(video):
        staged_path.parent.mkdir(parents=True, exist_ok=True)
        staged_path.write_bytes(b"SWAPPED benchmark frame")   # the agent's swap
        return real_check(video)

    ing.leakage.check = swap_then_check
    result = ing.ingest([cand], node_id="n1", attempt=1)[0]
    assert result.accepted
    clip = ing.clips.get(result.clip_id)
    assert ing.blobs.path(clip["video_digest"], "video").read_bytes() == original


def test_corrupt_video_is_rejected_and_the_batch_continues(tmp_path):
    """A non-video file raised out of ffprobe and aborted the batch,
    with no rejection recorded and later candidates never processed."""
    ing = _ingestor(tmp_path)
    bad = _candidate(tmp_path, "bad")
    bad.video.write_bytes(b"this is not an mp4")
    good = _candidate(tmp_path, "good", seconds=5.0)
    results = ing.ingest([bad, good], node_id="n1", attempt=1)
    assert not results[0].accepted
    assert any("could not read" in r for r in results[0].reasons)
    assert results[1].accepted
    from ar_kernel.archive.activity import activity
    assert [r["ok"] for r in activity(open_db(tmp_path), "n1")] == [0, 1]


def test_a_checker_crash_rejects_only_its_candidate(tmp_path, monkeypatch):
    from ar_kernel.data import ingest
    from ar_kernel.data.checker import CheckerError
    real = ingest.check_clip
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise CheckerError("checker bridge failed (rc=1)")
        return real(*args, **kwargs)
    monkeypatch.setattr(ingest, "check_clip", flaky)
    ing = _ingestor(tmp_path)
    results = ing.ingest([_candidate(tmp_path, "a"), _candidate(tmp_path, "b", seconds=5.0)], node_id="n1", attempt=1)
    [crashed] = [r for r in results if not r.accepted]         # the checks run at the same time: either one
    assert "checker bridge failed" in crashed.reasons[0]


def test_a_full_disk_while_checking_is_raised_not_a_rejection(tmp_path, monkeypatch):
    from ar_kernel.data import ingest

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(ingest, "check_clip", full)
    with pytest.raises(OSError, match="No space left"):
        _ingestor(tmp_path).ingest([_candidate(tmp_path, "a")], node_id="n1", attempt=1)
    assert not list((tmp_path / "quarantine").glob("*/*"))          # its held copy is discarded


def test_every_candidate_hitting_a_checker_crash_marks_them(tmp_path, monkeypatch):
    from ar_kernel.data import ingest
    from ar_kernel.data.checker import CheckerError
    monkeypatch.setattr(ingest, "check_clip", lambda *a, **k: (_ for _ in ()).throw(CheckerError("bridge died")))
    results = _ingestor(tmp_path).ingest([_candidate(tmp_path, "a"), _candidate(tmp_path, "b")], node_id="n1", attempt=1)
    assert all(not r.accepted and r.checker_failed for r in results)


def test_a_clip_whose_frames_cannot_be_extracted_is_rejected_alone(tmp_path, monkeypatch):
    """ffmpeg exits 0 without writing a frame when a clip's stated duration is longer than what
    decodes: opening the missing frame raised FileNotFoundError out of the whole call."""
    ing = _ingestor(tmp_path)
    real = ing.leakage.check

    def no_frame(video):
        if video.stat().st_size == short:
            raise FileNotFoundError(2, "No such file or directory", "/tmp/x/frame.png")
        return real(video)
    cands = [_candidate(tmp_path, "a"), _candidate(tmp_path, "b", seconds=5.0)]
    short = cands[0].video.stat().st_size
    monkeypatch.setattr(ing.leakage, "check", no_frame)
    first, second = ing.ingest(cands, node_id="n1", attempt=1)
    assert not first.accepted and "could not read the candidate" in first.reasons[0]
    assert second.accepted and cands[0].video.exists()


def test_clips_are_checked_several_at_a_time(tmp_path, monkeypatch):
    import threading
    from ar_kernel.data import ingest
    real, together = ingest.check_clip, threading.Barrier(2, timeout=60)

    def both_inside(*args, **kwargs):
        together.wait()                 # times out, and fails the test, unless two checks overlap
        return real(*args, **kwargs)
    monkeypatch.setattr(ingest, "check_clip", both_inside)
    results = _ingestor(tmp_path).ingest(
        [_candidate(tmp_path, "a"), _candidate(tmp_path, "b", seconds=5.0)], node_id="n1", attempt=1)
    assert [r.accepted for r in results] == [True, True]


def test_an_unexpected_error_gives_every_candidates_files_back(tmp_path, monkeypatch):
    ing = _ingestor(tmp_path)
    monkeypatch.setattr(ing.blobs, "put", lambda path, kind: (_ for _ in ()).throw(OSError("disk full")))
    cands = [_candidate(tmp_path, "a"), _candidate(tmp_path, "b", seconds=5.0)]
    with pytest.raises(OSError, match="disk full"):
        ing.ingest(cands, node_id="n1", attempt=1)
    assert all(c.video.exists() and c.annotation.exists() and c.pose.exists() for c in cands)
    assert not [p for p in (tmp_path / "quarantine").rglob("*") if p.is_file()]


def test_a_rejected_candidates_files_stay_where_they_were_staged(tmp_path):
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, "narrow", width=640, height=480)
    before = cand.video.read_bytes()
    result = ing.ingest([cand], node_id="n1", attempt=1)[0]
    assert not result.accepted
    assert cand.video.read_bytes() == before and cand.annotation.exists()
    assert not list((tmp_path / "quarantine").iterdir())


def test_rotated_clip_is_rejected_with_a_fix_hint(tmp_path):
    """WorldModel decodes frames in stored orientation; a rotated clip would train sideways."""
    import subprocess
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, "rot")
    rotated = cand.video.with_name("v_rot.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-display_rotation", "180",
                    "-i", str(cand.video), "-c", "copy", str(rotated)], check=True)
    rotated.replace(cand.video)
    result = ing.ingest([cand], node_id="n1", attempt=1)[0]
    assert not result.accepted
    assert any("rotation" in r and "re-encode" in r for r in result.reasons)


def test_clip_metadata_records_turns_and_intrinsics(tmp_path):
    ing = _ingestor(tmp_path)
    plain = _candidate(tmp_path, "plain")
    timed = _candidate(tmp_path, "timed", seconds=5.0, turns=[
        {"start_s": 0.0, "perspective": FP}, {"start_s": 2.5, "event": "A dog walks in.", "perspective": FP}])
    write_poses(timed.pose, n_frames=150, width=960, height=544, intrinsics=False)
    results = ing.ingest([plain, timed], node_id="n1", attempt=1)
    assert all(r.accepted for r in results), [r.reasons for r in results]
    meta = [ing.clips.get(r.clip_id)["metadata"] for r in results]
    assert [(m["turns"], m["has_intrinsics"]) for m in meta] == [(1, True), (2, False)]


def test_the_training_text_is_made_from_the_annotation_and_both_are_stored(tmp_path):
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, seconds=8.0, turns=[
        {"start_s": 0.0, "perspective": FP},
        {"start_s": 2.5, "event": "A camel steps out from behind the tree.", "perspective": FP},
        {"start_s": 5.0, "perspective": TP}])
    annotation = json.loads(cand.annotation.read_text())
    annotation["character_prompt"] = "A hiker in a red jacket."
    cand.annotation.write_text(json.dumps(annotation))
    [result] = ing.ingest([cand], node_id="n1", attempt=1)
    assert result.accepted, result.reasons
    clip = ing.clips.get(result.clip_id)
    scene = "A camera moves slowly through a bright room. A hiker in a red jacket."
    assert json.loads(ing.blobs.path(clip["caption_digest"], "caption").read_text()) == {
        "caption": scene,
        "segments": [
            {"time_range_s": [0.0, 2.5], "prompt": scene},
            {"time_range_s": [2.5, 5.0], "prompt": f"{scene} A camel steps out from behind the tree."},
            {"time_range_s": [5.0, 8.0], "prompt": f"{scene} The view switches from first-person to third-person, "
                                                   f"revealing the character from behind. {THIRD_PERSON_VIEW}"}]}
    assert json.loads(ing.blobs.path(clip["annotation_digest"], "annotation").read_text()) == annotation


def test_third_person_turns_end_with_the_perspective_sentence():
    turns = [{"start_s": 0.0, "event": "A dog walks in.", "perspective": TP}, {"start_s": 2.5, "perspective": TP},
             {"start_s": 5.0, "perspective": FP}]
    caption = caption_file({"scene_prompt": "A park.", "turns": turns}, 8.0)
    assert caption["caption"] == f"A park. {THIRD_PERSON_VIEW}"
    assert [s["prompt"] for s in caption["segments"]] == [
        f"A park. A dog walks in. {THIRD_PERSON_VIEW}", f"A park. {THIRD_PERSON_VIEW}",
        "A park. The view switches back to first-person, returning to the character's own eyes."]


def test_each_written_text_ends_as_a_sentence_in_the_training_text():
    turns = [{"start_s": 0.0, "event": "A dog walks in", "perspective": FP},
             {"start_s": 4.0, "event": 'A man shouts "stop!"', "perspective": FP}]
    caption = caption_file({"scene_prompt": "A park at dusk", "character_prompt": "A man in a coat,", "turns": turns}, 8.0)
    assert caption["caption"] == "A park at dusk. A man in a coat."
    assert [s["prompt"] for s in caption["segments"]] == [
        "A park at dusk. A man in a coat. A dog walks in.", 'A park at dusk. A man in a coat. A man shouts "stop!"']


@pytest.mark.parametrize("annotation,message", [
    ("not json", "not valid JSON"),
    ({"turns": [{"start_s": 0}]}, "scene_prompt is required"),
    ({"scene_prompt": "A room."}, "turns is required"),
    ({"scene_prompt": "A room.", "turns": [{"start_s": 1.0}]}, "turn 1 must start at 0"),
    ({"scene_prompt": "A room.", "turns": [{"start_s": 0, "perspective": FP}, {"start_s": 0, "perspective": FP}]},
     "not after turn 1"),
    ({"scene_prompt": "A room.", "turns": [{"start_s": 0}]}, "perspective is required"),
    ({"scene_prompt": "A room.", "turns": [{"start_s": 0, "perspective": FP}, {"start_s": 2.5}]}, "perspective is required"),
    ({"scene_prompt": "A room.", "turns": [{"start_s": 0, "event": "", "perspective": FP}]}, "event must be one sentence"),
    ({"scene_prompt": "A room.", "turns": [{"start_s": 0, "camera_motion": "W", "perspective": FP}]}, "unknown field 'camera_motion'"),
    ({"scene_prompt": "A room.", "caption": "x", "turns": [{"start_s": 0, "perspective": FP}]}, "unknown field 'caption'"),
    ({"scene_prompt": "A room.", "turns": [{"start_s": 0, "perspective": FP}, {"start_s": 9.0, "perspective": FP}]},
     "at or after the end of the video"),
])
def test_a_malformed_annotation_is_rejected(tmp_path, annotation, message):
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path)
    cand.annotation.write_text(annotation if isinstance(annotation, str) else json.dumps(annotation))
    [result] = ing.ingest([cand], node_id="n1", attempt=1)
    assert not result.accepted and any(message in r for r in result.reasons), result.reasons


@pytest.mark.parametrize("starts,reasons", [
    ([0.0, 2.5, 3.8], ["turn 2 lasts 1.29 s; every turn must last at least 1.4 s"]),
    ([0.0, 2.5, 7.0], ["turn 3 lasts 1.00 s; every turn must last at least 1.4 s"]),
    ([0.0, 1.0, 2.3], ["turn 2 lasts 1.29 s; every turn must last at least 1.4 s"]),   # padding moves both
])
def test_a_turn_too_short_to_train_is_rejected_in_seconds(tmp_path, starts, reasons):
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, seconds=8.0, fps=24, turns=[{"start_s": s, "perspective": FP} for s in starts])
    [result] = ing.ingest([cand], node_id="n1", attempt=1)
    assert not result.accepted and result.reasons == reasons


def _turns(second):
    return [{"start_s": 0.0, "perspective": FP}, {"start_s": second, "event": "A fox runs in.", "perspective": FP},
            {"start_s": 4.0, "perspective": FP}]


@pytest.mark.parametrize("fps,second", [(24, 1.0), (30, 1.0), (24, 2.3)])
def test_a_clip_whose_first_turn_is_too_short_to_train_on_is_stored_as_sent(tmp_path, fps, second):
    """The training view pads such a clip's start; the pool keeps what the agent sent."""
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, seconds=6.0, fps=fps, turns=_turns(second))
    sent = {key: getattr(cand, key).read_bytes() for key in ("video", "annotation", "pose")}
    [result] = ing.ingest([cand], node_id="n1", attempt=1)
    assert result.accepted, result.reasons
    clip = ing.clips.get(result.clip_id)
    assert clip["metadata"]["frames"] == 6 * fps and "padded_s" not in clip["metadata"]
    for key in sent:
        assert ing.blobs.path(clip[f"{key}_digest"], key).read_bytes() == sent[key]
    assert not list((tmp_path / "quarantine").iterdir())


def test_a_clip_rejected_while_its_first_turn_is_short_is_told_about_its_own_files(tmp_path):
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, seconds=4.0, fps=30, turns=_turns(1.0)[:2])
    write_poses(cand.pose, n_frames=100, width=960, height=544)     # the video has 120 frames
    [result] = ing.ingest([cand], node_id="n1", attempt=1)
    assert not result.accepted
    assert any("100" in r and "120" in r for r in result.reasons), result.reasons
    assert not any("first turn" in r or "frame 0" in r for r in result.reasons), result.reasons


@pytest.mark.parametrize("broken", ["ffmpeg", "poses"])
def test_padding_that_breaks_the_clip_is_the_kernels_fault_not_the_agents(tmp_path, monkeypatch, broken):
    import subprocess
    import numpy as np
    from ar_kernel.data import padding
    from ar_kernel.faults import KernelFault

    def bad_pad(video, pose, annotation, fps, out):
        if broken == "ffmpeg":
            raise subprocess.CalledProcessError(1, ["ffmpeg"])
        files = padding.pad_start(video, pose, annotation, fps, out)
        with np.load(files["pose"]) as arrays:
            np.savez(files["pose"], cam_c2w=arrays["cam_c2w"][:-5])
        return files
    monkeypatch.setattr("ar_kernel.data.ingest.pad_start", bad_pad)
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, seconds=6.0, fps=24, turns=_turns(1.0))
    with pytest.raises(KernelFault, match="pad"):
        ing.ingest([cand], node_id="n1", attempt=1)


def test_both_checks_of_a_clip_whose_first_turn_is_short_are_recorded(tmp_path):
    from ar_kernel import telemetry
    from conftest import telemetry_payload, telemetry_records
    telemetry.open(tmp_path)
    telemetry.start("ar.run")
    ing = _ingestor(tmp_path)
    [result] = ing.ingest([_candidate(tmp_path, seconds=6.0, fps=24, turns=_turns(1.0))], node_id="n1", attempt=1)
    assert result.accepted, result.reasons
    [checker] = [telemetry_payload(tmp_path, d["inputs"]) for d in telemetry_records(tmp_path)
                 if d["kind"] == "decision" and telemetry_payload(tmp_path, d["inputs"])["check"] == "clip checker"]
    assert not checker["as_sent"]["ok"] and checker["report"]["ok"] and checker["start_pad_frames"] == 33


def test_a_first_turn_event_with_a_long_enough_first_turn_is_accepted(tmp_path):
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, seconds=6.0, fps=24, turns=[
        {"start_s": 0.0, "event": "A fox runs in.", "perspective": FP}, {"start_s": 57 / 24, "perspective": FP}])
    [result] = ing.ingest([cand], node_id="n1", attempt=1)
    assert result.accepted, result.reasons


def test_turns_of_exactly_the_shortest_lengths_are_accepted(tmp_path):
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path, seconds=89 / 24, fps=24, turns=[
        {"start_s": 0.0, "perspective": FP}, {"start_s": 57 / 24, "event": "Rain begins to fall.", "perspective": FP}])
    write_poses(cand.pose, n_frames=89, width=960, height=544)
    [result] = ing.ingest([cand], node_id="n1", attempt=1)
    assert result.accepted, result.reasons


def test_a_reingest_takes_a_hidden_clip_but_not_a_visible_one(tmp_path):
    ing = _ingestor(tmp_path)
    cand = _candidate(tmp_path)
    [first] = ing.ingest([cand], node_id="n1", attempt=1)
    ing.clips.hide("n1", "fail1")
    ing.ingest([cand], node_id="n2", attempt=1)
    ing.ingest([cand], node_id="n3", attempt=1)                                   # visible now: n2 keeps it
    assert ing.clips.get(first.clip_id)["ingested_by"] == "n2"


def _path(n=120, step=0.02):
    import numpy as np
    c2w = np.tile(np.eye(4), (n, 1, 1))
    c2w[:, 2, 3] = np.arange(n) * step
    return c2w


SMOOTH = "mandelbrot=size=960x544:rate=30"       # a picture that changes evenly from frame to frame


def _joined(path, at=57, n=120):
    """Two shots joined at frame `at`: the same motion, another picture from there on."""
    import subprocess
    filters = (f"[0:v]trim=end_frame={at}[a];[0:v]trim=end_frame={n - at},negate[b];[a][b]concat=n=2:v=1"
               if at else f"[0:v]trim=end_frame={n}")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", SMOOTH, "-filter_complex", filters,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _stepped(path, add, share=1.0):
    """A slowly drifting picture whose first `share` of columns gets `add` grey levels brighter from frame 57 on:
    one jump of about `add * share` grey levels between frames 56 and 57."""
    import subprocess
    import numpy as np
    x = np.arange(320)
    frames = np.stack([np.repeat((127 + 10 * np.sin((x + 0.5 * n) / 30.0))[None, :], 180, axis=0) for n in range(120)])
    frames[57:, :, :int(320 * share)] += add
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "320x180",
                    "-r", "24", "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(path)],
                   input=np.round(frames).astype(np.uint8).tobytes(), check=True)
    return path


def test_a_cut_is_a_large_picture_jump_or_a_smaller_one_with_a_camera_jump(tmp_path):
    import numpy as np
    from ar_kernel.data.ingest import find_cut
    one_shot = _joined(tmp_path / "one.mp4", at=0)
    joined = _joined(tmp_path / "joined.mp4")                 # another picture: a jump of tens of grey levels
    small = _stepped(tmp_path / "small.mp4", 3)               # about 3 grey levels
    flicker = _stepped(tmp_path / "flicker.mp4", 1, 0.6)      # under 1 grey level
    jumped = _path()
    jumped[57:, 2, 3] += 1.0
    turned = _path()
    c, s = np.cos(np.radians(40)), np.sin(np.radians(40))
    turned[57:, :3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    late = _path()
    late[61:, 2, 3] += 1.0                                    # four frames after the picture jump
    both = "a cut between frames 56 and 57: picture and camera jump"
    assert find_cut(_path(), one_shot) is None
    assert find_cut(jumped, one_shot) is None                 # the camera estimate jumps, the picture does not
    assert find_cut(_path(), joined) == "a cut between frames 56 and 57: picture jumps"
    assert find_cut(jumped, joined) == find_cut(turned, joined) == both
    assert find_cut(_path(), small) is None                   # too small to count alone
    assert find_cut(jumped, small) == find_cut(turned, small) == both
    assert find_cut(late, small) is None
    assert find_cut(jumped, flicker) is None                  # flicker, even with a camera jump


def test_motion_that_starts_and_goes_on_is_not_a_cut(tmp_path):
    """A camera that holds nearly still, then moves to the end: both signals rise far above their medians."""
    import subprocess
    import numpy as np
    from ar_kernel.data.ingest import find_cut
    x = np.arange(320)
    shift = np.concatenate([np.arange(80) * 0.25, 20 + np.arange(1, 41) * 4.0])      # pixels moved by each frame
    frames = np.stack([np.repeat((127 + 100 * np.sin((x + s) / 9.0))[None, :], 180, axis=0) for s in shift])
    video = tmp_path / "onset.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "320x180",
                    "-r", "24", "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(video)],
                   input=frames.astype(np.uint8).tobytes(), check=True)
    poses = np.tile(np.eye(4), (120, 1, 1))
    poses[:, 0, 3] = shift * 0.01
    assert find_cut(poses, video) is None


def test_a_clip_with_a_cut_is_rejected(tmp_path):
    import numpy as np
    ing = _ingestor(tmp_path)
    candidate = _candidate(tmp_path)
    _joined(candidate.video)
    poses = _path()
    poses[57:, 2, 3] += 1.0
    np.savez(candidate.pose, cam_c2w=poses.astype(np.float32))
    [result] = ing.ingest([candidate], node_id="n1", attempt=1)
    assert not result.accepted
    assert result.reasons == ["a cut between frames 56 and 57: picture and camera jump; "
                              "a training clip must be one continuous shot"]


import json

from ar_kernel.isolation import EXCLUDED_CLIP

COPIED = "Torch sconces on both walls cast flickering orange light."     # from an evaluation prompt


@pytest.mark.parametrize("annotation", [
    {"scene_prompt": f"A corridor. {COPIED}", "turns": [{"start_s": 0, "perspective": FP}]},
    {"scene_prompt": "A corridor.", "character_prompt": COPIED, "turns": [{"start_s": 0, "perspective": FP}]},
    {"scene_prompt": "A corridor.", "turns": [{"start_s": 0, "event": COPIED, "perspective": FP}]},
])
def test_excluded_candidates_get_one_neutral_reason(tmp_path, annotation):
    ing = _ingestor(tmp_path)
    c = _candidate(tmp_path)
    c.annotation.write_text(json.dumps(annotation))
    [result] = ing.ingest([c], node_id="n1", attempt=1)
    assert result.accepted is False and result.reasons == [EXCLUDED_CLIP]


def test_reasons_and_warnings_name_the_candidates_files_not_the_kernels_paths(tmp_path):
    """No message carries the kernel's temp path (runs/<run>/tmp/probe_<hex>/captions/c.json)."""
    ing = _ingestor(tmp_path)
    bad = _candidate(tmp_path, "bad")
    write_poses(bad.pose, n_frames=100, width=960, height=544)
    good = _candidate(tmp_path, "good", seconds=5.0)
    write_poses(good.pose, n_frames=150, width=960, height=544, intrinsics=False)
    rejected, accepted = ing.ingest([bad, good], node_id="n1", attempt=1)
    texts = [*rejected.reasons, *accepted.warnings]
    assert accepted.accepted and accepted.warnings and not rejected.accepted
    assert not any(str(tmp_path) in t or "probe_" in t for t in texts), texts
    assert rejected.reasons[0].startswith("the pose file: 100 poses for 120 video frames")


def test_each_candidate_is_an_activity_row_with_its_reasons_shaped(tmp_path):
    from ar_kernel.archive.activity import activity
    ing = _ingestor(tmp_path)
    accepted, rejected = ing.ingest([_candidate(tmp_path), _candidate(tmp_path, "c2", width=1280, height=720)],
                                    node_id="n1", attempt=1)
    rows = activity(open_db(tmp_path), "n1")
    assert [(r["attempt"], r["kind"], r["name"], r["ok"]) for r in rows] == [(1, "ingest", None, 0),
                                                                              (1, "ingest", accepted.clip_id, 1)]
    assert rows[0]["detail"].splitlines() == [" ".join(r.split()) for r in rejected.reasons]


def test_each_candidate_is_a_span_of_check_decisions_and_its_files_are_kept(tmp_path):
    from ar_kernel import telemetry
    from ar_kernel.telemetry import tree
    from conftest import telemetry_payload, telemetry_records
    telemetry.open(tmp_path)
    telemetry.start("ar.run")
    ing = _ingestor(tmp_path)
    good, small = _candidate(tmp_path, "a"), _candidate(tmp_path, "b", width=640, height=360)
    with telemetry.span("tool.data_ingest") as sp:
        accepted, rejected = ing.ingest([good, small], node_id="n1", attempt=1)
        sp.output = {}
    assert accepted.accepted and not rejected.accepted
    records = telemetry_records(tmp_path)
    candidates = [r for r in records if r["kind"] == "start" and r["name"] == "ingest.candidate"]
    assert [c["parent"] for c in candidates] == [sp.id, sp.id]
    checks = {c["span"]: [(d["chosen"], telemetry_payload(tmp_path, d["inputs"])["check"])
                          for d in records if d["kind"] == "decision" and d["span"] == c["span"]] for c in candidates}
    assert ("reject", "size") in [v for vs in checks.values() for v in vs]
    assert all(chosen == "pass" for vs in checks.values() if ("reject", "size") not in vs for chosen, _ in vs)
    kept = [r for r in records if r["kind"] == "start" and r["name"] == "file.kept"]
    assert len(kept) == 6 and {telemetry_payload(tmp_path, r["inputs"])["how"] for r in kept} == {"read"}
    video = ing.clips.get(accepted.clip_id)["video_digest"]
    assert (tmp_path / "telemetry" / "files" / video).stat().st_nlink == 2     # a link to the stored blob
    assert tree.check(tree.load(tmp_path)) == []
