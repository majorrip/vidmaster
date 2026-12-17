"""Stage 1: inspect, standardize, demux.

- ffprobe every input (resolution, codec, VFR/CFR, duration, audio).
- Stitch several clips into one timeline (optional).
- Cut the test clip (optional).
- Extract the chosen audio track as 24-bit / 48 kHz WAV.
The video is only re-encoded (losslessly, FFV1) when stitching or cutting a
test clip; otherwise later stages read the original file directly. The
VFR -> CFR lock happens in the stage 4 render with the `fps` filter.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from ..config import section_hash
from ..context import Ctx
from ..ffmpeg import atomic, human, run_ffmpeg
from ..probe import MediaInfo, probe

STAGE = "s1_ingest"


def _fingerprint(paths: list[Path]) -> list:
    return [[str(p.resolve()), p.stat().st_size, int(p.stat().st_mtime)] for p in paths]


def stage_hash(ctx: Ctx) -> str:
    j = ctx.job
    return section_hash(_fingerprint(ctx.inputs), j.ingest.stitch, j.ingest.force_cfr,
                        j.ingest.audio_track, j.ingest.test_clip if ctx.test else None)


def run(ctx: Ctx) -> None:
    h = stage_hash(ctx)
    ctx.hashes["s1"] = h
    infos = [probe(p) for p in ctx.inputs]
    ctx.src = infos[0]
    st = ctx.state
    if st.is_done(STAGE, h):
        d = st.get(STAGE)
        ctx.video = MediaInfo.from_dict(d["video_info"])
        ctx.audio_wav = Path(d["files"]["audio"]) if "audio" in d["files"] else None
        ctx.offset, ctx.length = d["offset"], d["length"]
        ctx.say(f"[green]✓ stage 1[/] cached: {Path(ctx.video.path).name}")
        return

    for i in infos:
        ctx.say(f"  {Path(i.path).name}: {i.width}x{i.height} {i.vcodec} {i.pix_fmt} "
                f"@ {float(i.fps_f):.3f} fps{' (VFR)' if i.vfr else ''}, "
                f"{i.duration:.1f}s, {len(i.audio)} audio track(s), {human(i.size_bytes)}")
        if i.interlaced:
            ctx.say("  [yellow]interlaced source: will deinterlace (bwdif) in stage 4[/]")
    d = ctx.dir(STAGE)
    files: dict[str, Path] = {}
    a_idx = ctx.job.ingest.audio_track
    video_path = Path(infos[0].path)
    has_audio = all(len(i.audio) > a_idx for i in infos) if ctx.job.ingest.stitch \
        else len(infos[0].audio) > a_idx
    offset, length = 0.0, None

    # ---- stitch -------------------------------------------------------------
    if ctx.job.ingest.stitch and len(infos) > 1:
        first = infos[0]
        W, H = first.width, first.height
        fps = Fraction(ctx.job.ingest.force_cfr).limit_denominator(1001) \
            if ctx.job.ingest.force_cfr else first.fps_f
        args, parts = [], []
        for k, i in enumerate(infos):
            args += ["-i", i.path]
        fc = []
        for k, i in enumerate(infos):
            fc.append(f"[{k}:v:0]scale={W}:{H}:force_original_aspect_ratio=decrease,"
                      f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar={first.sar},"
                      f"fps={fps.numerator}/{fps.denominator},format=yuv420p10le[v{k}]")
            if len(i.audio) > a_idx:
                fc.append(f"[{k}:a:{a_idx}]aresample=48000,aformat=sample_fmts=s32:"
                          f"channel_layouts=stereo[a{k}]")
            else:
                fc.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={i.duration:.3f},"
                          f"aformat=sample_fmts=s32[a{k}]")
            parts.append(f"[v{k}][a{k}]")
        fc.append("".join(parts) + f"concat=n={len(infos)}:v=1:a=1[v][a]")
        stitched = d / "stitched.mkv"
        wav = d / "stitched_audio.wav"
        total = sum(i.duration for i in infos)
        with atomic(stitched) as tv, atomic(wav) as ta:
            run_ffmpeg(args + ["-filter_complex", ";".join(fc),
                               "-map", "[v]", "-c:v", "ffv1", "-level", "3", "-g", "1",
                               "-slices", "16", "-slicecrc", "1", str(tv),
                               "-map", "[a]", "-c:a", "pcm_s24le", str(ta)],
                       "stitching clips", total_seconds=total)
        video_path, has_audio, a_idx = stitched, True, 0
        files["stitched"] = stitched
        files["stitched_audio"] = wav

    # ---- test clip ----------------------------------------------------------
    win = ctx.test_clip_window() if ctx.test else None
    if win:
        start, secs = win
        src_dur = probe(video_path).duration
        if start >= src_dur:
            start = max(0.0, src_dur / 3)
            ctx.say(f"  [yellow]test-clip start is past the end; using {start:.1f}s[/]")
        secs = min(secs, max(0.5, src_dur - start))
        clip = d / "test_clip.mkv"
        pix = "yuv420p10le" if ctx.src.bit_depth > 8 else "yuv420p"
        with atomic(clip) as tmp:
            run_ffmpeg(["-ss", f"{start:.3f}", "-i", video_path, "-t", f"{secs:.3f}",
                        "-map", "0:v:0", "-an", "-sn", "-dn", "-c:v", "ffv1", "-level", "3",
                        "-g", "1", "-pix_fmt", pix, "-fps_mode", "passthrough", str(tmp)],
                       "cutting test clip", total_seconds=secs)
        files["test_clip"] = clip
        audio_src = files.get("stitched_audio", Path(infos[0].path))
        offset, length = start, secs
        if has_audio:
            wav = d / "audio.wav"
            amap = "0:a:0" if "stitched_audio" in files else f"0:a:{a_idx}"
            with atomic(wav) as tmp:
                run_ffmpeg(["-ss", f"{start:.3f}", "-i", audio_src, "-t", f"{secs:.3f}",
                            "-map", amap, "-c:a", "pcm_s24le", "-ar", "48000", str(tmp)],
                           "extracting audio", total_seconds=secs)
            files["audio"] = wav
        video_path = clip
    elif has_audio:
        if "stitched_audio" in files:
            files["audio"] = files["stitched_audio"]
        else:
            wav = d / "audio.wav"
            with atomic(wav) as tmp:
                run_ffmpeg(["-i", video_path, "-map", f"0:a:{a_idx}", "-vn",
                            "-c:a", "pcm_s24le", "-ar", "48000", str(tmp)],
                           "extracting audio (24-bit/48 kHz)",
                           total_seconds=infos[0].duration)
            files["audio"] = wav

    vinfo = probe(video_path)
    # A test clip / stitched file keeps the nominal rate of the source.
    vinfo.fps = str(ctx.src.fps_f if not ctx.job.ingest.force_cfr
                    else Fraction(ctx.job.ingest.force_cfr).limit_denominator(1001))
    vinfo.vfr = ctx.src.vfr
    vinfo.interlaced = ctx.src.interlaced
    vinfo.sar = ctx.src.sar
    ctx.video = vinfo
    ctx.audio_wav = files.get("audio")
    ctx.offset, ctx.length = offset, length
    if ctx.src.vfr:
        ctx.say(f"  VFR source: locking to {float(vinfo.fps_f):.3f} fps CFR in stage 4")
    st.mark(STAGE, h, files, video_info=vinfo.to_dict(), offset=offset, length=length)
    ctx.say("[green]✓ stage 1[/] ingest done")
