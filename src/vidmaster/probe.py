"""ffprobe parsing."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

from .ffmpeg import ffprobe, run


def _frac(s) -> Fraction | None:
    try:
        f = Fraction(str(s).replace(":", "/"))
        return f if f > 0 else None
    except (ValueError, ZeroDivisionError):
        return None


@dataclass
class MediaInfo:
    path: str
    width: int
    height: int
    sar: str              # "1/1"
    fps: str              # nominal frame rate as fraction "24000/1001"
    vfr: bool
    duration: float
    vcodec: str
    pix_fmt: str
    bit_depth: int
    interlaced: bool
    rotation: int
    frames: int
    size_bytes: int
    audio: list[dict] = field(default_factory=list)

    @property
    def fps_f(self) -> Fraction:
        return Fraction(self.fps)

    @property
    def sar_f(self) -> Fraction:
        return Fraction(self.sar)

    @property
    def display_aspect(self) -> float:
        return self.width * float(self.sar_f) / self.height

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MediaInfo":
        return cls(**d)


def probe(path: Path) -> MediaInfo:
    path = Path(path)
    out = run([ffprobe(), "-v", "error", "-print_format", "json", "-show_streams",
               "-show_format", str(path)]).stdout
    info = json.loads(out)
    vids = [s for s in info.get("streams", []) if s.get("codec_type") == "video"
            and not s.get("disposition", {}).get("attached_pic")]
    if not vids:
        raise ValueError(f"{path.name}: no video stream")
    v = vids[0]
    w, h = int(v["width"]), int(v["height"])
    sar = _frac(v.get("sample_aspect_ratio")) or Fraction(1)
    avg = _frac(v.get("avg_frame_rate"))
    r = _frac(v.get("r_frame_rate"))
    fps = r or avg or Fraction(30)
    vfr = bool(avg and r and abs(float(avg) - float(r)) / float(r) > 0.005)
    if vfr and avg and float(r) > 2 * float(avg):   # r_frame_rate is often a timebase guess
        fps = avg
    # snap near-standard rates (e.g. 29.97 written as 2997/100)
    for std in (Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001),
                Fraction(24), Fraction(25), Fraction(30), Fraction(50), Fraction(60)):
        if abs(float(fps) - float(std)) < 0.01:
            fps = std
    dur = float(v.get("duration") or info.get("format", {}).get("duration") or 0)
    rot = 0
    for sd in v.get("side_data_list") or []:
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    if "rotate" in (v.get("tags") or {}):
        rot = int(v["tags"]["rotate"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    pix = v.get("pix_fmt", "yuv420p")
    depth = int(v.get("bits_per_raw_sample") or (10 if "10" in pix else 12 if "12" in pix else 8))
    frames = int(v.get("nb_frames") or 0) or int(round(dur * float(fps)))
    audio = []
    for a in info.get("streams", []):
        if a.get("codec_type") == "audio":
            audio.append(dict(index=a.get("index"), codec=a.get("codec_name"),
                              channels=a.get("channels"), rate=a.get("sample_rate"),
                              lang=(a.get("tags") or {}).get("language")))
    return MediaInfo(path=str(path), width=w, height=h, sar=str(sar), fps=str(fps), vfr=vfr,
                     duration=dur, vcodec=v.get("codec_name", "?"), pix_fmt=pix,
                     bit_depth=depth,
                     interlaced=v.get("field_order", "progressive") not in ("progressive",
                                                                            "unknown", None),
                     rotation=rot, frames=frames,
                     size_bytes=int(info.get("format", {}).get("size") or path.stat().st_size),
                     audio=audio)
