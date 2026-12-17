"""Upscaler adapter interface. Add a backend by subclassing Upscaler and
registering it in upscalers/__init__.py."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable


class NoGPUError(RuntimeError):
    """The backend can't run on this machine (no usable GPU)."""


class Upscaler(ABC):
    name: str = "base"

    @abstractmethod
    def scales(self, model: str) -> tuple[int, ...]:
        """Scale factors the model supports, smallest first."""

    @abstractmethod
    def upscale_dir(self, src: Path, dst: Path, scale: int, model: str,
                    expected: int, on_progress: Callable[[int], None]) -> None:
        """Upscale every PNG in `src` into `dst` (same file names)."""

    def describe(self) -> str:
        return self.name

    def pick_scale(self, model: str, need: float) -> int:
        s = self.scales(model)
        for x in s:
            if x >= need - 0.03:
                return x
        return s[-1]
