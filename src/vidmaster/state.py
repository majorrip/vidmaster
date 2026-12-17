"""Per-stage JSON checkpoints.

work/<job>/<input>/state.json holds, for every finished stage, the hash of the
settings it ran with and the files it produced. A stage is skipped when its
hash (which includes the hashes of the stages before it) is unchanged and its
outputs still exist.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path


class State:
    def __init__(self, work: Path):
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.path = self.work / "state.json"
        self.data: dict = {}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.data = {}

    _lock = threading.RLock()   # stage 6 writes from its own thread

    def _save(self) -> None:
        tmp = self.path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.path)

    def is_done(self, stage: str, h: str) -> bool:
        st = self.data.get(stage)
        if not st or st.get("hash") != h:
            return False
        return all(Path(p).exists() for p in st.get("files", {}).values())

    def get(self, stage: str) -> dict:
        return self.data.get(stage, {})

    def mark(self, stage: str, h: str, files: dict[str, str], **extra) -> None:
        with self._lock:
            self._mark(stage, h, files, **extra)

    def _mark(self, stage, h, files, **extra) -> None:
        self.data[stage] = {"hash": h, "files": {k: str(v) for k, v in files.items()},
                            "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
        self._save()

    def invalidate(self, stage: str) -> None:
        with self._lock:
            if stage in self.data:
                del self.data[stage]
                self._save()
