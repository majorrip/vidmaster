"""Stage 4: color / exposure normalization and the lossless intermediate.

Renders stages 2-4 in one pass into a 10-bit intermediate (FFV1 by default,
or near-lossless HEVC 10-bit for long videos when disk space is tight).
"""
from __future__ import annotations

import re
import statistics

from ..config import section_hash
from ..context import Ctx
from ..ffmpeg import atomic, ffmpeg, free_bytes, human, run, run_ffmpeg
from ..probe import probe
from . import s2_stabilize, s3_cleanup

STAGE = "s4_color"


def auto_levels(ctx: Ctx) -> tuple[float, float]:
    """Measure black/white points on ~60 sampled frames (signalstats)."""
    n = max(1, int(ctx.video.frames / 60))
    res = run([ffmpeg(), "-hide_banner", "-nostdin", "-i", ctx.video.path, "-map", "0:v:0",
               "-vf", f"select='not(mod(n\\,{n}))',scale=640:-2,format=yuv420p,signalstats,"
                      "metadata=print:key=lavfi.signalstats.YMIN:key=lavfi.signalstats.YMAX",
               "-fps_mode", "vfr", "-f", "null", "-"], check=False)
    lo = [float(x) for x in re.findall(r"YMIN=([\d.]+)", res.stderr)]
    hi = [float(x) for x in re.findall(r"YMAX=([\d.]+)", res.stderr)]
    if not lo:
        return 0.0, 1.0
    # limited-range luma: 16..235
    bp = max(0.0, (statistics.median(lo) - 16) / 219)
    wp = min(1.0, (statistics.median(hi) - 16) / 219)
    bp = min(bp, 0.15)
    wp = max(wp, 0.80)
    return round(bp, 3), round(wp, 3)


def color_filters(ctx: Ctx) -> list[str]:
    c = ctx.job.color
    if not c.enabled:
        return []
    bp, wp = c.black_point, c.white_point
    if c.auto_levels:
        bp, wp = auto_levels(ctx)
        ctx.say(f"  auto levels: black point {bp}, white point {wp}")
    f = []
    if bp > 0 or wp < 1:
        f.append(f"colorlevels=rimin={bp}:gimin={bp}:bimin={bp}:rimax={wp}:gimax={wp}:bimax={wp}")
    if any(c.shadows_rgb + c.midtones_rgb + c.highlights_rgb):
        (rs, gs, bs), (rm, gm, bm), (rh, gh, bh) = c.shadows_rgb, c.midtones_rgb, c.highlights_rgb
        f.append(f"colorbalance=rs={rs}:gs={gs}:bs={bs}:rm={rm}:gm={gm}:bm={bm}:"
                 f"rh={rh}:gh={gh}:bh={bh}")
    if (c.gamma, c.contrast, c.saturation) != (1.0, 1.0, 1.0):
        f.append(f"eq=gamma={c.gamma}:contrast={c.contrast}:saturation={c.saturation}")
    return f


def run_stage(ctx: Ctx) -> None:
    c = ctx.job.color
    h = section_hash(ctx.hashes["s3"], c)
    ctx.hashes["s4"] = h
    if ctx.state.is_done(STAGE, h):
        ctx.say("[green]✓ stage 4[/] cached intermediate")
        return
    d = ctx.dir(STAGE)
    out = d / "intermediate.mkv"
    v = ctx.video
    # disk check: estimate FFV1 at ~1.6 bytes/pixel (10-bit 4:2:0)
    dur = v.duration
    px = v.width * v.height * float(ctx.fps) * dur
    est = px * (1.6 if c.intermediate == "ffv1" else 0.15)
    free = free_bytes(d)
    ctx.say(f"  intermediate ({c.intermediate}) ≈ {human(est)}, free space {human(free)}")
    if free < 5 * ctx.src.size_bytes or free < est * 1.2:
        ctx.say("  [yellow]warning: low disk space for intermediates. Free some space or set "
                "color.intermediate to \"hevc_vlossless\".[/]")
        if free < est:
            raise RuntimeError("not enough disk space for the intermediate")

    vf = (s2_stabilize.pre_filters(ctx) + s2_stabilize.render_filters(ctx)
          + s3_cleanup.filters(ctx) + color_filters(ctx) + ["format=yuv420p10le"])
    if c.intermediate == "ffv1":
        enc = ["-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "16", "-slicecrc", "1"]
    else:
        g = max(1, round(float(ctx.fps)))
        enc = ["-c:v", "libx265", "-preset", "fast", "-crf", "6", "-g", str(g),
               "-x265-params", "log-level=error"]
    cwd = ctx.dir(s2_stabilize.STAGE)     # vidstab reads transforms.trf relatively
    with atomic(out) as tmp:
        run_ffmpeg(["-i", v.path, "-map", "0:v:0", "-an", "-sn", "-dn",
                    "-vf", ",".join(vf), "-fps_mode", "cfr", "-r", ctx.fps_s] + enc
                   + [str(tmp)], "stages 2-4: rendering 10-bit intermediate",
                   total_seconds=dur, cwd=cwd)
    info = probe(out)
    ctx.state.mark(STAGE, h, {"intermediate": out}, filters=vf, frames=info.frames,
                   width=info.width, height=info.height)
    ctx.say(f"[green]✓ stage 4[/] intermediate {info.width}x{info.height}, {human(out.stat().st_size)}")
