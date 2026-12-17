"""CPU fallback: plain Lanczos resize with ffmpeg (no AI)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from ..ffmpeg import ffmpeg, run
from .base import Upscaler


class LanczosUpscaler(Upscaler):
    name = "lanczos"

    def scales(self, model: str) -> tuple[int, ...]:
        return (2, 3, 4)

    def upscale_dir(self, src: Path, dst: Path, scale: int, model: str,
                    expected: int, on_progress: Callable[[int], None]) -> None:
        run([ffmpeg(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
             "-start_number", "1", "-i", src / "%08d.png",
             "-vf", f"scale=iw*{scale}:ih*{scale}:flags=lanczos",
             "-start_number", "1", dst / "%08d.png"])
        on_progress(expected)
