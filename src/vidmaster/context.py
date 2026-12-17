"""Shared state passed to every stage."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from .config import Job, parse_ts
from .ffmpeg import console
from .probe import MediaInfo
from .state import State


@dataclass
class Ctx:
    job: Job
    inputs: list[Path]
    unit: str                      # name of this unit of work (input stem or "stitched")
    work: Path
    state: State
    test: bool = False
    hashes: dict[str, str] = field(default_factory=dict)
    # filled by stage 1
    src: MediaInfo | None = None   # info of the first original input
    video: MediaInfo | None = None  # info of the stage-1 video actually processed
    audio_wav: Path | None = None
    offset: float = 0.0            # where the processed video starts in the original
    length: float | None = None    # test-clip length

    def dir(self, stage: str) -> Path:
        d = self.work / stage
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def fps(self) -> Fraction:
        return self.video.fps_f

    @property
    def fps_s(self) -> str:
        f = self.fps
        return f"{f.numerator}/{f.denominator}"

    def say(self, msg: str) -> None:
        console.print(msg)

    def test_clip_window(self) -> tuple[float, float] | None:
        tc = self.job.ingest.test_clip
        if not tc:
            return None
        return parse_ts(tc.start), tc.seconds
