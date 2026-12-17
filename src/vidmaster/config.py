"""Job configuration schema (pydantic v2).

A job is a JSON file. Every section has safe defaults, so the smallest valid
job is {"name": "x", "ingest": {"inputs": ["video.mp4"]}}.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_TS = re.compile(r"^(\d+:)?\d{1,2}:\d{1,2}(\.\d+)?$|^\d+(\.\d+)?$")


def parse_ts(ts: str | float | int) -> float:
    """'01:02:03.5', '02:03', '93.5' or a number -> seconds."""
    if isinstance(ts, (int, float)):
        return float(ts)
    ts = ts.strip()
    if not _TS.match(ts):
        raise ValueError(f"bad timestamp {ts!r}, use HH:MM:SS or seconds")
    sec = 0.0
    for part in ts.split(":"):
        sec = sec * 60 + float(part)
    return sec


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class TestClip(_M):
    start: str = "00:00:30"
    seconds: float = Field(15, gt=0, le=600)

    @field_validator("start")
    @classmethod
    def _v(cls, v):
        parse_ts(v)
        return v


class CropRect(_M):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class Ingest(_M):
    inputs: list[Path] = Field(min_length=1)
    stitch: bool = False                    # join all inputs into one timeline
    force_cfr: float | None = Field(None, gt=0)   # None = auto (nominal fps)
    audio_track: int = Field(0, ge=0)       # which audio track to restore
    test_clip: TestClip | None = None


class Stabilize(_M):
    enabled: bool = False
    shakiness: int = Field(5, ge=1, le=10)
    accuracy: int = Field(15, ge=1, le=15)
    smoothing: int = Field(15, ge=1, le=100)
    zoom: float = Field(0, ge=-20, le=20)   # % extra zoom, 0 = auto-free borders off
    crop: CropRect | None = None            # plain crop rectangle in source pixels


class Cleanup(_M):
    deflicker: bool = False
    deflicker_size: int = Field(5, ge=2, le=129)
    deblock: Literal["off", "light", "medium"] = "off"
    denoise: Literal["off", "light", "medium", "strong"] = "light"
    denoise_filter: Literal["hqdn3d", "atadenoise", "nlmeans"] = "hqdn3d"
    # Sharpening before AI upscaling is intentionally not offered (it causes halos).


class Color(_M):
    enabled: bool = False
    auto_levels: bool = False               # stretch black/white points automatically
    black_point: float = Field(0.0, ge=0, le=0.5)
    white_point: float = Field(1.0, ge=0.5, le=1.0)
    gamma: float = Field(1.0, ge=0.3, le=3.0)
    contrast: float = Field(1.0, ge=0.5, le=2.0)
    saturation: float = Field(1.0, ge=0.0, le=3.0)
    # Color balance shift, -1..1, for shadows / midtones / highlights (R, G, B).
    shadows_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    midtones_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    highlights_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    intermediate: Literal["ffv1", "hevc_vlossless"] = "ffv1"


class Upscale(_M):
    backend: Literal["realesrgan-ncnn", "lanczos"] = "realesrgan-ncnn"
    model: Literal["realesrgan-x4plus", "realesr-animevideov3",
                   "realesrgan-x4plus-anime"] = "realesr-animevideov3"
    two_pass_to_4k: bool = False            # AI to 1080p first, then a second AI 2x pass
    tile: int | Literal["auto"] = "auto"
    gpu: int | None = None
    threads: str = "1:2:2"                  # Real-ESRGAN load:proc:save
    chunk_seconds: int = Field(20, ge=2, le=600)
    mezzanine: Literal["hevc_vlossless", "ffv1"] = "hevc_vlossless"


class Audio(_M):
    mode: Literal["passthrough", "speech", "mixed"] = "passthrough"
    denoise_db: float = Field(12, ge=0, le=40)   # afftdn noise reduction amount
    rnnoise: bool = True                    # speech: also use RNNoise (arnndn) if model present
    target_lufs: float = Field(-14, ge=-24, le=-9)
    true_peak_db: float = Field(-1.0, ge=-3, le=0)
    highpass_hz: int = Field(90, ge=0, le=200)
    presence_hz: int = Field(3500, ge=1500, le=8000)
    presence_db: float = Field(2.0, ge=-6, le=6)
    compress: bool = True
    vocal_gain_db: float = Field(0.0, ge=-12, le=12)   # mixed mode re-blend
    music_gain_db: float = Field(0.0, ge=-12, le=12)
    demucs_device: Literal["auto", "cuda", "cpu"] = "auto"


class Framing(_M):
    resolution: Literal["2160p", "1080p"] = "2160p"
    mode: Literal["fit", "fill", "cinema"] = "fit"
    cinema_ratio: float = Field(2.39, ge=1.78, le=3.0)


class BlendOverride(_M):
    start: str
    end: str
    opacity: float = Field(0.25, ge=0, le=1)

    @field_validator("start", "end")
    @classmethod
    def _v(cls, v):
        parse_ts(v)
        return v


class Output(_M):
    codec: Literal["hevc10", "h264"] = "hevc10"
    encoder: Literal["cpu", "nvenc", "qsv", "amf"] = "cpu"
    crf: int = Field(17, ge=10, le=28)
    preset: str | None = None               # None = good default per encoder
    grain_percent: float = Field(1.0, ge=0, le=3)
    audio_bitrate: str = "320k"
    out_dir: Path = Path("output")


class Job(_M):
    name: str = Field(min_length=1, pattern=r"^[\w .\-]+$")
    ingest: Ingest
    stabilize: Stabilize = Stabilize()
    cleanup: Cleanup = Cleanup()
    color: Color = Color()
    upscale: Upscale = Upscale()
    audio: Audio = Audio()
    framing: Framing = Framing()
    blend_overrides: list[BlendOverride] = []
    qa_snapshots: int = Field(6, ge=0, le=40)
    output: Output = Output()
    work_dir: Path = Path("work")

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: Path) -> "Job":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        job = cls.model_validate(data)
        base = Path(path).resolve().parent
        # relative paths in the job file are relative to the job file
        job.ingest.inputs = [p if p.is_absolute() else (base / p) for p in job.ingest.inputs]
        if not job.output.out_dir.is_absolute():
            job.output.out_dir = base / job.output.out_dir
        if not job.work_dir.is_absolute():
            job.work_dir = base / job.work_dir
        return job

    def save(self, path: Path) -> None:
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)


def section_hash(*parts) -> str:
    """Stable hash of config sections (pydantic models, dicts, strings)."""
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, BaseModel):
            p = p.model_dump(mode="json")
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]
