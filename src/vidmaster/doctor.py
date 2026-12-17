"""Dependency checker: `vidmaster doctor`."""
from __future__ import annotations

import importlib.util
import re
import sys
import tempfile
from pathlib import Path

from rich.table import Table

from .ffmpeg import TOOLS, console, find_tool, free_bytes, human, run
from .stages.s6_audio import rnnoise_model
from .upscalers.realesrgan_ncnn import gpu_memory_mb

FILTERS = ["vidstabdetect", "vidstabtransform", "deflicker", "deblock", "hqdn3d",
           "atadenoise", "nlmeans", "colorlevels", "colorbalance", "blend", "noise",
           "afftdn", "arnndn", "loudnorm", "alimiter", "acompressor"]
ENCODERS = ["libx265", "libx264", "ffv1", "hevc_nvenc", "h264_nvenc", "hevc_qsv",
            "hevc_amf", "aac"]


def doctor(work: Path = Path("work")) -> bool:
    ok = True
    t = Table(title="vidmaster doctor", show_lines=False)
    t.add_column("check")
    t.add_column("status")
    t.add_column("details")

    def row(name, good, detail, required=True):
        nonlocal ok
        if not good and required:
            ok = False
        t.add_row(name, "[green]ok[/]" if good else ("[red]missing[/]" if required
                                                     else "[yellow]optional[/]"), detail)

    row("python", sys.version_info >= (3, 11), sys.version.split()[0])
    ff = find_tool("ffmpeg", "ffmpeg", required=False)
    fp = find_tool("ffprobe", "ffmpeg", required=False)
    row("ffmpeg", bool(ff), ff or "run setup_windows.ps1")
    row("ffprobe", bool(fp), fp or "")
    if ff:
        ver = run([ff, "-hide_banner", "-nostdin", "-version"], check=False).stdout.splitlines()[0]
        row("ffmpeg version", True, ver[:70])
        flt = run([ff, "-hide_banner", "-nostdin", "-filters"], check=False).stdout
        # flag columns differ between ffmpeg versions: take the first word after them
        have = set(re.findall(r"^\s*[A-Z.|]{2,6}\s+(\w+)\s", flt, re.M))
        miss = [f for f in FILTERS if f not in have]
        if len(have) < 50:   # unknown table layout: ask about each filter instead
            import subprocess
            miss = []
            for f in FILTERS:
                try:
                    r = subprocess.run([ff, "-hide_banner", "-nostdin", "-h", f"filter={f}"],
                                       stdin=subprocess.DEVNULL, capture_output=True,
                                       text=True, timeout=15)
                    if f"Filter {f}" not in r.stdout:
                        miss.append(f)
                except subprocess.TimeoutExpired:
                    miss.append(f)
        row("ffmpeg filters", not miss, "all present" if not miss else
            "missing: " + ", ".join(miss) + " (use the 'full' ffmpeg build)")
        enc = run([ff, "-hide_banner", "-nostdin", "-encoders"], check=False).stdout
        haveenc = set(re.findall(r"^\s*[VAS][F.][S.][X.][B.][D.]\s+(\S+)", enc, re.M))
        for e in ENCODERS:
            req = e in ("libx265", "libx264", "ffv1", "aac")
            row(f"encoder {e}", e in haveenc, "" if e in haveenc else
                "not in this ffmpeg build", required=req)
    rs = find_tool("realesrgan-ncnn-vulkan", "realesrgan", required=False)
    row("Real-ESRGAN", bool(rs), rs or "run setup_windows.ps1 (else Lanczos fallback)")
    if rs:
        models = sorted(p.stem for p in (Path(rs).parent / "models").glob("*.param"))
        row("Real-ESRGAN models", bool(models), ", ".join(models))
        if ff:
            with tempfile.TemporaryDirectory() as td:
                src, dst = Path(td) / "a.png", Path(td) / "b.png"
                run([ff, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                     "testsrc2=s=64x64", "-frames:v", "1", src], check=False)
                r = run([rs, "-i", src, "-o", dst, "-n", "realesr-animevideov3", "-s", "2",
                         "-m", Path(rs).parent / "models"], check=False)
                gpu = re.findall(r"\[\d+ ([^\]]+)\]", r.stderr)
                row("Vulkan GPU test", dst.exists(), (gpu[0].split("  ")[0] if gpu else "")
                    or r.stderr.strip()[-120:])
    g = gpu_memory_mb()
    row("NVIDIA GPU", bool(g), f"{g[0]}, {g[1]} MB VRAM ({g[2]} MB free)" if g else
        "nvidia-smi not found (fine for AMD/Intel)", required=False)
    row("RNNoise model", bool(rnnoise_model()), str(rnnoise_model() or
        f"put a .rnnn file in {TOOLS / 'models'} (setup does this)"), required=False)
    dem = importlib.util.find_spec("demucs") is not None
    row("Demucs (stems)", dem, "installed" if dem else "pip install -e .\\[stems]",
        required=False)
    if dem:
        try:
            import torch
            row("PyTorch CUDA", torch.cuda.is_available(), f"torch {torch.__version__}",
                required=False)
        except Exception as e:
            row("PyTorch", False, str(e)[:80], required=False)
    gr = importlib.util.find_spec("gradio") is not None
    row("Gradio (web UI)", gr, "installed" if gr else "pip install -e .\\[ui]", required=False)
    row("free disk (work)", True, human(free_bytes(work)))
    console.print(t)
    console.print("[green]Ready.[/]" if ok else "[red]Fix the missing items above.[/]")
    return ok
