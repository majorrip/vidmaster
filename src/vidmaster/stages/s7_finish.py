"""Stage 7: blend-back, grain, final encode, mux, A/V sync check, QA report."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import parse_ts, section_hash
from ..context import Ctx
from ..ffmpeg import atomic, ffprobe, human, run, run_ffmpeg
from ..qa.report import build_report
from . import s4_color, s5_upscale, s6_audio

STAGE = "s7_finish"


def encoder_args(ctx: Ctx) -> tuple[list[str], bool]:
    o = ctx.job.output
    q = str(o.crf)
    pre = o.preset
    if o.codec == "hevc10":
        a = {
            "cpu": ["-c:v", "libx265", "-preset", pre or "slow", "-crf", q,
                    "-pix_fmt", "yuv420p10le", "-profile:v", "main10",
                    "-x265-params", "log-level=error"],
            "nvenc": ["-c:v", "hevc_nvenc", "-preset", pre or "p7", "-tune", "hq",
                      "-rc", "vbr", "-cq", q, "-b:v", "0", "-spatial-aq", "1",
                      "-profile:v", "main10", "-pix_fmt", "p010le"],
            "qsv": ["-c:v", "hevc_qsv", "-preset", pre or "slow", "-global_quality", q,
                    "-profile:v", "main10", "-pix_fmt", "p010le"],
            "amf": ["-c:v", "hevc_amf", "-quality", pre or "quality", "-rc", "cqp",
                    "-qp_i", q, "-qp_p", q, "-profile:v", "main10", "-pix_fmt", "p010le"],
        }[o.encoder]
        return a + ["-tag:v", "hvc1"], True
    a = {
        "cpu": ["-c:v", "libx264", "-preset", pre or "slow", "-crf", q, "-profile:v", "high"],
        "nvenc": ["-c:v", "h264_nvenc", "-preset", pre or "p7", "-tune", "hq", "-rc", "vbr",
                  "-cq", q, "-b:v", "0", "-profile:v", "high"],
        "qsv": ["-c:v", "h264_qsv", "-preset", pre or "slow", "-global_quality", q],
        "amf": ["-c:v", "h264_amf", "-quality", pre or "quality", "-rc", "cqp",
                "-qp_i", q, "-qp_p", q],
    }[o.encoder]
    return a + ["-pix_fmt", "yuv420p"], False


def output_path(ctx: Ctx) -> Path:
    o = ctx.job.output
    name = ctx.job.name if ctx.unit == "stitched" or len(ctx.job.ingest.inputs) == 1 \
        else f"{ctx.job.name}_{ctx.unit}"
    tag = f"_{ctx.job.framing.resolution}"
    if ctx.test:
        tag += f"_test{int(ctx.offset)}s"
    return Path(o.out_dir) / f"{name}{tag}.mp4"


def _durations(path: Path) -> tuple[float, float | None]:
    out = run([ffprobe(), "-v", "error", "-print_format", "json", "-show_streams", path]).stdout
    v = a = None
    for s in json.loads(out)["streams"]:
        d = float(s.get("duration") or 0)
        if s["codec_type"] == "video" and v is None:
            v = d
        elif s["codec_type"] == "audio" and a is None:
            a = d
    return v or 0.0, a


def run_stage(ctx: Ctx) -> Path:
    j = ctx.job
    h = section_hash(ctx.hashes["s5"], ctx.hashes["s6"], j.blend_overrides, j.output,
                     j.qa_snapshots, ctx.offset)
    ctx.hashes["s7"] = h
    out = output_path(ctx)
    if ctx.state.is_done(STAGE, h) and out.exists():
        ctx.say(f"[green]✓ stage 7[/] cached: {out}")
        return out
    concat = Path(ctx.state.get(s5_upscale.STAGE)["files"]["concat"])
    inter = Path(ctx.state.get(s4_color.STAGE)["files"]["intermediate"])
    p = s5_upscale.framing_plan(ctx)
    dur = ctx.video.duration

    args = ["-f", "concat", "-safe", "0", "-i", concat]
    n_in = 1
    fc = ["[0:v]setpts=PTS-STARTPTS[m0]"]
    cur = "m0"

    # blend-back of the pre-upscale master over chosen shots (times in the original video)
    blends = []
    for b in j.blend_overrides:
        s, e = parse_ts(b.start) - ctx.offset, parse_ts(b.end) - ctx.offset
        if e > 0 and s < dur:
            blends.append((max(0.0, s), min(dur, e), b.opacity))
    if blends:
        args += ["-i", inter]
        ref = n_in
        n_in += 1
        place = ",".join(p.crop_filter() + p.place_filter() + ["format=yuv420p10le"])
        fc.append(f"[{ref}:v]setpts=PTS-STARTPTS,{place},split={len(blends)}"
                  + "".join(f"[b{k}]" for k in range(len(blends))))
        for k, (s, e, op) in enumerate(blends):
            fc.append(f"[{cur}][b{k}]blend=all_expr='A*{1 - op:.3f}+B*{op:.3f}':"
                      f"enable='between(t,{s:.3f},{e:.3f})'[m{k + 1}]")
            cur = f"m{k + 1}"
        ctx.say(f"  blending the pre-upscale master back over {len(blends)} shot(s)")

    post = []
    if j.output.grain_percent > 0:
        post.append(f"noise=alls={max(1, round(j.output.grain_percent * 4))}:allf=t")
    enc, _ = encoder_args(ctx)
    fc.append(f"[{cur}]{','.join(post + ['setsar=1']) }[vout]")

    # audio
    s6 = ctx.state.get(s6_audio.STAGE)
    amaps, acodec = [], []
    if s6.get("mode") not in (None, "none", "passthrough"):
        args += ["-i", s6["files"]["master"]]
        amaps = ["-map", f"{n_in}:a:0"]
        acodec = ["-c:a", "aac", "-b:a", j.output.audio_bitrate, "-ar", "48000"]
        n_in += 1
    elif s6.get("mode") == "passthrough":
        if j.ingest.stitch and len(ctx.inputs) > 1:
            args += ["-i", ctx.audio_wav]          # stitched timeline: use its WAV
            amaps = ["-map", f"{n_in}:a:0"]
            acodec = ["-c:a", "aac", "-b:a", j.output.audio_bitrate, "-ar", "48000"]
        else:                                       # copy every original audio track
            seek = (["-ss", f"{ctx.offset:.3f}"] if ctx.offset else []) + \
                   (["-t", f"{ctx.length:.3f}"] if ctx.length else [])
            args += seek + ["-i", ctx.inputs[0]]
            amaps = ["-map", f"{n_in}:a?"]
            mp4_ok = {"aac", "ac3", "eac3", "mp3", "alac", "opus", "flac"}
            if all(a.get("codec") in mp4_ok for a in ctx.src.audio):
                acodec = ["-c:a", "copy"]
            else:   # e.g. PCM / DTS / TrueHD: many players can't play these in MP4
                ctx.say("  original audio codec isn't MP4-friendly; converting to AAC "
                        f"{j.output.audio_bitrate}")
                acodec = ["-c:a", "aac", "-b:a", j.output.audio_bitrate, "-ar", "48000"]
        n_in += 1

    def encode(acodec_now):
        with atomic(out) as tmp:
            run_ffmpeg(args + ["-filter_complex", ";".join(fc), "-map", "[vout]"] + amaps
                       + enc + acodec_now + ["-r", ctx.fps_s, "-movflags", "+faststart",
                                             "-metadata", "comment=vidmaster", str(tmp)],
                       "stage 7: final encode", total_seconds=dur)

    try:
        encode(acodec)
    except Exception:
        if acodec[:2] == ["-c:a", "copy"]:
            ctx.say("  original audio codec can't be copied into MP4; using AAC "
                    f"{j.output.audio_bitrate}")
            encode(["-c:a", "aac", "-b:a", j.output.audio_bitrate])
        else:
            raise

    # sync check
    vd, ad = _durations(out)
    frame = 1 / float(ctx.fps)
    sync_ok = ad is None or abs(vd - ad) <= max(0.1, 3 * frame)
    if ad is not None:
        msg = f"video {vd:.3f}s, audio {ad:.3f}s (diff {abs(vd - ad) * 1000:.0f} ms)"
        ctx.say(("  A/V check ok: " if sync_ok else "  [yellow]A/V length mismatch: ") + msg
                + ("" if sync_ok else "[/]"))
    report = None
    if j.qa_snapshots:
        report = build_report(ctx, out, inter, p)
        ctx.say(f"  QA report: {report}")
    ctx.state.mark(STAGE, h, {"output": out}, sync_ok=sync_ok, video_s=vd, audio_s=ad,
                   report=str(report) if report else None)
    ctx.say(f"[green]✓ stage 7[/] {out} ({human(out.stat().st_size)})")
    return out
