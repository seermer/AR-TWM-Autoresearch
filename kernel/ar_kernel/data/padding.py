"""A clip whose first turn is too short to train on, padded at its start with copies of its first frame."""
from __future__ import annotations
import io
import json
from pathlib import Path

import numpy as np

from .. import fs, subproc
from . import annotation as ann


def pad_start(video: Path, pose: Path, annotation: dict, fps: float, out: Path) -> dict[str, Path] | None:
    """The clip's video, poses (and per-frame intrinsics), and caption with its start padded until its first turn
    can be trained on, written under `out` as video.mp4, pose.npz, and caption.json; None when it needs no pad."""
    frames = ann.start_pad(annotation, fps)
    if not frames:
        return None
    files = {"video": out / "video.mp4", "pose": out / "pose.npz", "caption": out / "caption.json"}
    fs.mkdir(out)
    subproc.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", f"tpad=start={frames}:start_mode=clone",
                 "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(files["video"])], check=True)
    with np.load(pose) as arrays:
        data = {key: arrays[key] for key in arrays.files}
    for key in ("cam_c2w", "intrinsics"):
        if key in data and (key == "cam_c2w" or data[key].ndim == 3):
            data[key] = np.concatenate([np.repeat(data[key][:1], frames, axis=0), data[key]])
    buffer = io.BytesIO()
    np.savez(buffer, **data)
    fs.write_bytes(files["pose"], buffer.getvalue())
    n = len(data["cam_c2w"])
    caption = ann.caption_file(ann.shifted(annotation, frames / fps), n / fps)
    fs.write_text(files["caption"], json.dumps(caption, indent=1))
    return files
