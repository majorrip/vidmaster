"""Stage 2: stabilization (2-pass vid.stab) and an optional crop rectangle.

Pass 1 (vidstabdetect) runs here and caches transforms.trf. Pass 2
(vidstabtransform) is applied inside the stage 4 render, so the video is only
decoded/encoded once for stages 2-4.
"""
from __future__ import annotations

from ..config import section_hash
from ..context import Ctx
from ..ffmpeg import run_ffmpeg

STAGE = "s2_stabilize"


def pre_filters(ctx: Ctx) -> list[str]:
    """Filters applied before stabilization (shared by detect and render)."""
    f = []
    if ctx.video.interlaced:
        f.append("bwdif=mode=send_frame")
    if ctx.src.vfr or ctx.job.ingest.force_cfr:
        f.append(f"fps={ctx.fps_s}")
    return f


def run(ctx: Ctx) -> None:
    cfg = ctx.job.stabilize
    h = section_hash(ctx.hashes["s1"], cfg)
    ctx.hashes["s2"] = h
    if ctx.state.is_done(STAGE, h):
        ctx.say("[green]✓ stage 2[/] cached")
        return
    files = {}
    if cfg.enabled:
        d = ctx.dir(STAGE)
        trf = d / "transforms.trf"
        tmp_name = "transforms.tmp.trf"
        vf = pre_filters(ctx) + [f"vidstabdetect=shakiness={cfg.shakiness}:"
                                 f"accuracy={cfg.accuracy}:result={tmp_name}"]
        # vid.stab can't parse Windows drive letters in result=, so run in the folder.
        run_ffmpeg(["-i", ctx.video.path, "-map", "0:v:0", "-vf", ",".join(vf),
                    "-f", "null", "-"], "stabilize: analysing motion",
                   total_seconds=ctx.video.duration, cwd=d)
        import os
        os.replace(d / tmp_name, trf)
        files["trf"] = trf
    ctx.state.mark(STAGE, h, files)
    ctx.say("[green]✓ stage 2[/] " + ("motion analysed" if cfg.enabled else "stabilization off"))


def render_filters(ctx: Ctx) -> list[str]:
    cfg = ctx.job.stabilize
    f = []
    if cfg.enabled:
        rel = "transforms.trf"   # render also runs with cwd = stage 2 folder
        f.append(f"vidstabtransform=input={rel}:smoothing={cfg.smoothing}:"
                 f"zoom={cfg.zoom}:optzoom={0 if cfg.zoom else 1}:interpol=bicubic")
    if cfg.crop:
        c = cfg.crop
        w = min(c.w, ctx.video.width - c.x) // 2 * 2
        h = min(c.h, ctx.video.height - c.y) // 2 * 2
        f.append(f"crop={w}:{h}:{c.x}:{c.y}")
    return f
