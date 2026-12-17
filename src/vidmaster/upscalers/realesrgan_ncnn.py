"""Real-ESRGAN through realesrgan-ncnn-vulkan (NVIDIA / AMD / Intel via Vulkan).

Tile size is picked from free VRAM and halved automatically when the GPU runs
out of memory.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from ..ffmpeg import _kill, _popen_flags, find_tool, log
from .base import NoGPUError, Upscaler

MODELS = {
    "realesr-animevideov3": (2, 3, 4),
    "realesrgan-x4plus": (4,),
    "realesrgan-x4plus-anime": (4,),
}
_OOM = re.compile(r"vkAllocateMemory|out of memory|vkQueueSubmit failed|"
                  r"VK_ERROR_OUT_OF_DEVICE_MEMORY|vkWaitForFences", re.I)
_NOGPU = re.compile(r"invalid gpu device|vkCreateInstance failed|no vulkan|"
                    r"vkEnumeratePhysicalDevices", re.I)


def gpu_memory_mb() -> tuple[str, int, int] | None:
    """(name, total MB, free MB) of the first NVIDIA GPU, via nvidia-smi."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi, "--query-gpu=name,memory.total,memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=10).stdout.strip().splitlines()
        name, total, free = [x.strip() for x in out[0].split(",")]
        return name, int(total), int(free)
    except Exception:
        return None


def tile_for_vram(free_mb: int | None, model: str) -> int:
    """Conservative tile sizes. 0 lets ncnn decide (fine on big cards)."""
    if free_mb is None:
        return 256
    heavy = model != "realesr-animevideov3"
    if free_mb >= 10000:
        return 0
    if free_mb >= 6000:
        return 400 if heavy else 0
    if free_mb >= 3500:
        return 256
    if free_mb >= 2000:
        return 128
    return 64


class RealESRGANNcnn(Upscaler):
    name = "realesrgan-ncnn"

    def __init__(self, tile: int | str = "auto", gpu: int | None = None,
                 threads: str = "1:2:2"):
        self.exe = find_tool("realesrgan-ncnn-vulkan", "realesrgan")
        self.models_dir = Path(self.exe).parent / "models"
        self.gpu = gpu
        self.threads = threads
        self.auto_tile = tile == "auto"
        self.tile = None if self.auto_tile else int(tile)

    def scales(self, model: str) -> tuple[int, ...]:
        return MODELS[model]

    def describe(self) -> str:
        g = gpu_memory_mb()
        return ("Real-ESRGAN ncnn-vulkan" + (f" on {g[0]} ({g[2]} MB free)" if g else ""))

    def _tile(self, model: str) -> int:
        if self.tile is None:
            g = gpu_memory_mb()
            self.tile = tile_for_vram(g[2] if g else None, model)
            log(f"realesrgan tile size: {self.tile} (free VRAM: {g[2] if g else '?'} MB)")
        return self.tile

    def upscale_dir(self, src: Path, dst: Path, scale: int, model: str,
                    expected: int, on_progress: Callable[[int], None]) -> None:
        if not (self.models_dir / f"{model}.param").exists() and \
                not (self.models_dir / f"{model}-x{scale}.param").exists():
            raise RuntimeError(f"model files for {model} not found in {self.models_dir}")
        while True:
            tile = self._tile(model)
            err = self._run_once(src, dst, scale, model, tile, expected, on_progress)
            done = len(list(dst.glob("*.png")))
            if err is None and done == expected:
                return
            if err and _NOGPU.search(err):
                raise NoGPUError(err.strip()[-500:])
            oom = bool(err and _OOM.search(err)) or done < expected
            next_tile = (256 if tile == 0 else tile // 2)
            if oom and next_tile >= 32:
                log(f"realesrgan failed with tile {tile}, retrying with {next_tile}")
                self.tile = next_tile
                for p in dst.glob("*.png"):
                    p.unlink()
                continue
            raise RuntimeError(f"Real-ESRGAN failed ({done}/{expected} frames):\n"
                               + (err or "")[-1500:])

    def _run_once(self, src, dst, scale, model, tile, expected, on_progress) -> str | None:
        cmd = [self.exe, "-i", str(src), "-o", str(dst), "-n", model, "-s", str(scale),
               "-m", str(self.models_dir), "-f", "png", "-j", self.threads, "-t", str(tile)]
        if self.gpu is not None:
            cmd += ["-g", str(self.gpu)]
        log("$ " + " ".join(cmd))
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             text=True, encoding="utf-8", errors="replace", **_popen_flags())
        lines: list[str] = []

        def reader():
            for line in p.stderr:
                if "%" not in line:          # skip per-tile percentage spam
                    lines.append(line)
        t = threading.Thread(target=reader, daemon=True)
        t.start()
        try:
            while p.poll() is None:
                time.sleep(1.0)
                on_progress(len(list(dst.glob("*.png"))))
        except KeyboardInterrupt:
            _kill(p)
            raise
        t.join(timeout=5)
        on_progress(len(list(dst.glob("*.png"))))
        text = "".join(lines)
        if text.strip():
            log(text.strip()[-3000:])
        if p.returncode != 0:
            return text or f"exit code {p.returncode}"
        return None
