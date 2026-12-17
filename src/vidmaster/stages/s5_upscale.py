"""Stage 5: AI upscaling.

The stage 4 intermediate is split into chunks (stream copy). For each chunk:
frames -> PNG -> upscaler backend (one or two passes) -> framed onto the
16:9 canvas -> mezzanine chunk (near-lossless HEVC 10-bit or FFV1). PNGs are
deleted after each chunk, and finished chunks are skipped on resume.
Film grain is added in stage 7 so it can be tuned without re-running the AI.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from ..config import section_hash
from ..context import Ctx
from ..ffmpeg import atomic, console, ffmpeg, frames_progress, human, run
from ..framing import plan
from ..upscalers import LanczosUpscaler, NoGPUError, get_upscaler
from . import s4_color

STAGE = "s5_upscale"


def framing_plan(ctx: Ctx):
    s4 = ctx.state.get(s4_color.STAGE)
    return plan(s4["width"], s4["height"], ctx.src.sar_f, ctx.job.framing)


def mezzanine_args(ctx: Ctx) -> list[str]:
    u, o = ctx.job.upscale, ctx.job.output
    if u.mezzanine == "ffv1":
        return ["-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "16",
                "-pix_fmt", "yuv420p10le"]
    if o.encoder == "nvenc":
        return ["-c:v", "hevc_nvenc", "-profile:v", "main10", "-pix_fmt", "p010le",
                "-preset", "p5", "-rc", "constqp", "-qp", "12"]
    return ["-c:v", "libx265", "-preset", "fast", "-crf", "8", "-pix_fmt", "yuv420p10le",
            "-x265-params", "log-level=error"]


def passes(ctx: Ctx, p, up) -> list[tuple[int, tuple[int, int] | None]]:
    """[(ai_scale, resize_to or None)] - resize_to=None means 'last pass'."""
    u = ctx.job.upscale
    if u.two_pass_to_4k and ctx.job.framing.resolution == "2160p":
        mid = p.content_for("1080p")
        need1 = max(mid[0] / p.src_w, mid[1] / p.src_h)
        s1 = up.pick_scale(u.model, need1)
        need2 = p.content_w / mid[0]
        s2 = up.pick_scale(u.model, need2)
        if need1 <= 1.05:
            return [(s2, None)]
        return [(s1, mid), (s2, None)]
    return [(up.pick_scale(u.model, p.scale_needed()), None)]


def run_stage(ctx: Ctx) -> None:
    u = ctx.job.upscale
    h = section_hash(ctx.hashes["s4"], u, ctx.job.framing, ctx.job.output.encoder)
    ctx.hashes["s5"] = h
    if ctx.state.is_done(STAGE, h):
        ctx.say("[green]✓ stage 5[/] cached upscale")
        return
    d = ctx.dir(STAGE)
    marker = d / "settings.hash"
    if marker.exists() and marker.read_text() != h:
        ctx.say("  upscale settings changed: discarding old chunks")
        shutil.rmtree(d)
        d.mkdir()
    marker.write_text(h)
    inter = Path(ctx.state.get(s4_color.STAGE)["files"]["intermediate"])
    p = framing_plan(ctx)

    try:
        up = get_upscaler(u)
    except Exception as e:  # tool missing
        ctx.say(f"  [yellow]{e}\n  falling back to Lanczos (no AI)[/]")
        up = LanczosUpscaler()
    need = p.scale_needed()
    plan_passes = passes(ctx, p, up)
    ctx.say(f"  {up.describe()}, model {u.model}; picture {p.src_w}x{p.src_h} -> "
            f"{p.content_w}x{p.content_h} on {p.canvas_w}x{p.canvas_h} "
            f"(needs {need:.2f}x; AI passes: {' then '.join(f'x{s}' for s, _ in plan_passes)})")
    if need <= 1.0:
        ctx.say("  [yellow]source is already at/above target size: AI adds little here[/]")

    # split (stream copy). FFV1 is intra-only so cuts are exact; HEVC cuts at keyframes.
    src_dir = d / "src"
    if not (src_dir / ".done").exists():
        shutil.rmtree(src_dir, ignore_errors=True)
        src_dir.mkdir()
        run([ffmpeg(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-i", inter,
             "-map", "0:v:0", "-c", "copy", "-f", "segment", "-segment_time",
             str(u.chunk_seconds), "-reset_timestamps", "1", src_dir / "c%05d.mkv"])
        (src_dir / ".done").write_text("ok")
    chunks = sorted(src_dir.glob("c*.mkv"))
    out_dir = d / "out"
    out_dir.mkdir(exist_ok=True)

    total = ctx.state.get(s4_color.STAGE).get("frames") or ctx.video.frames
    done_frames = sum(int((out_dir / (c.stem + ".ok")).read_text())
                      for c in chunks if (out_dir / (c.stem + ".ok")).exists())
    place = ",".join(p.place_filter() + ["format=yuv420p10le"])
    crop = p.crop_filter()
    t_start, new_frames = time.time(), 0

    with frames_progress() as prog:
        task = prog.add_task("stage 5: AI upscaling", total=total, completed=done_frames,
                             fps="")
        for c in chunks:
            ok = out_dir / (c.stem + ".ok")
            dst = out_dir / (c.stem + ".mkv")
            if ok.exists() and dst.exists():
                continue
            frames = d / "frames"
            shutil.rmtree(frames, ignore_errors=True)
            frames.mkdir()
            run([ffmpeg(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-i", c,
                 "-map", "0:v:0", "-fps_mode", "passthrough"]
                + (["-vf", ",".join(crop)] if crop else [])
                + ["-pix_fmt", "rgb24", "-start_number", "1", frames / "%08d.png"])
            n = len(list(frames.glob("*.png")))
            cur = frames
            for k, (scale, resize_to) in enumerate(plan_passes):
                nxt = d / f"up{k}"
                shutil.rmtree(nxt, ignore_errors=True)
                nxt.mkdir()
                base_done = done_frames

                def cb(x, base=base_done, k=k):
                    # show progress of the last pass only
                    if k == len(plan_passes) - 1:
                        el = max(1e-6, time.time() - t_start)
                        prog.update(task, completed=base + x,
                                    fps=f"{(new_frames + x) / el:.2f} fps")
                try:
                    up.upscale_dir(cur, nxt, scale, u.model, n, cb)
                except NoGPUError as e:
                    console.print(f"  [yellow]no usable Vulkan GPU ({e}); "
                                  "falling back to Lanczos[/]")
                    up = LanczosUpscaler()
                    up.upscale_dir(cur, nxt, scale, u.model, n, cb)
                if resize_to:
                    rs = d / f"up{k}r"
                    shutil.rmtree(rs, ignore_errors=True)
                    rs.mkdir()
                    run([ffmpeg(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
                         "-start_number", "1", "-i", nxt / "%08d.png", "-vf",
                         f"scale={resize_to[0]}:{resize_to[1]}:flags=lanczos",
                         "-start_number", "1", rs / "%08d.png"])
                    shutil.rmtree(nxt)
                    nxt = rs
                if cur != frames:
                    shutil.rmtree(cur, ignore_errors=True)
                cur = nxt
            shutil.rmtree(frames, ignore_errors=True)
            with atomic(dst) as tmp:
                run([ffmpeg(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
                     "-framerate", ctx.fps_s, "-start_number", "1", "-i", cur / "%08d.png",
                     "-vf", place, "-r", ctx.fps_s] + mezzanine_args(ctx) + [str(tmp)])
            shutil.rmtree(cur, ignore_errors=True)
            ok.write_text(str(n))
            done_frames += n
            new_frames += n
            prog.update(task, completed=done_frames)

    lst = d / "concat.txt"
    with atomic(lst) as tmp:
        tmp.write_text("".join(
            "file '" + (out_dir / (c.stem + ".mkv")).resolve().as_posix().replace("'", r"'\''")
            + "'\n" for c in chunks), encoding="utf-8")
    size = sum((out_dir / (c.stem + ".mkv")).stat().st_size for c in chunks)
    ctx.state.mark(STAGE, h, {"concat": lst}, frames=done_frames, backend=up.name,
                   passes=[s for s, _ in plan_passes])
    ctx.say(f"[green]✓ stage 5[/] upscaled {done_frames} frames ({human(size)})")
