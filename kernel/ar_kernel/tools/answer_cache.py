"""The vision model's answers, kept per run: the same question about the same input is asked once."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .. import fs, telemetry


class AnswerCache:
    """Answers under <run>/cache/<tool>/, keyed by the input and every setting that shapes the answer."""

    def __init__(self, run_dir: Path, tool: str, settings: dict) -> None:
        self.dir = Path(run_dir) / "cache" / tool
        self.settings = json.dumps(settings, sort_keys=True)

    def key(self, *parts: str | bytes) -> str:
        h = hashlib.sha256(self.settings.encode())
        for part in parts:
            data = part.encode() if isinstance(part, str) else part
            h.update(len(data).to_bytes(8, "big") + data)
        return h.hexdigest()

    def get(self, key: str, **where):
        """The answer held for `key`, or None; a hit is logged with `where` (the job and its item)."""
        path = self.dir / f"{key}.json"
        if not path.exists():
            return None
        telemetry.log("answer_cache", json.dumps({"hit": str(path), **where}, ensure_ascii=False))
        return json.loads(path.read_text())

    def put(self, key: str, value) -> None:
        fs.mkdir(self.dir)
        fs.write_text(self.dir / f"{key}.json", json.dumps(value, ensure_ascii=False), atomic=True)
