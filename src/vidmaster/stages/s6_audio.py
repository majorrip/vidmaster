"""Stage 6: audio restoration and mastering (runs in parallel with stages 2-5).

Modes
- passthrough: original audio is copied untouched into the final file.
- speech: voice-focused cleanup. With Demucs installed the voice is isolated
  and the background tucked under it; then FFT denoise + RNNoise (arnndn).
- mixed: Demucs splits vocals / instrumental; vocals get denoise + presence,
  the instrumental gets rumble cleanup; then they are re-blended.
Mastering for speech/mixed: high-pass, presence EQ, gentle compression,
2-pass EBU R128 loudnorm to the target LUFS, true-peak limiter, 24-bit/48 kHz.

Note: ffmpeg has no real de-reverb filter; we don't pretend to do one.
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

from ..config import section_hash
from ..context import Ctx
from ..ffmpeg import TOOLS, atomic, ffmpeg, log, run

STAGE = "s6_audio"


def demucs_available() -> bool:
    return importlib.util.find_spec("demucs") is not None


def rnnoise_model() -> Path | None:
    for p in sorted((TOOLS / "models").glob("*.rnnn")) if (TOOLS / "models").is_dir() else []:
        return p
    return None


_CWD: Path | None = None   # folder of the RNNoise model (filter args can't hold C:\\ paths)


def _ff(args: list) -> subprocess.CompletedProcess:
    return run([ffmpeg(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error"]
               + [str(Path(a).resolve()) if isinstance(a, Path) else a for a in args],
               cwd=_CWD)


def _demucs(ctx: Ctx, wav: Path, d: Path) -> tuple[Path, Path]:
    cfg = ctx.job.audio
    dev = cfg.demucs_device
    if dev == "auto":
        try:
            import torch  # noqa
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            dev = "cpu"
    out = d / "stems"
    stereo = d / "stereo.wav"
    _ff(["-i", wav, "-ac", "2", "-c:a", "pcm_s24le", stereo])
    ctx.say(f"  audio: separating vocals / instrumental with Demucs ({dev})...")
    run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
         "-d", dev, "--int24", "-o", out, stereo])
    base = out / "htdemucs" / stereo.stem
    return base / "vocals.wav", base / "no_vocals.wav"


def _measure_loudness(src: Path, pre: str, cfg) -> dict | None:
    af = (pre + "," if pre else "") + \
        f"loudnorm=I={cfg.target_lufs}:TP={cfg.true_peak_db}:LRA=11:print_format=json"
    res = run([ffmpeg(), "-hide_banner", "-nostdin", "-i", src, "-af", af, "-f", "null", "-"],
              check=False)
    m = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, re.S)
    if not m:
        log("loudnorm pass 1 produced no stats")
        return None
    return json.loads(m[-1])


def run_stage(ctx: Ctx) -> None:
    cfg = ctx.job.audio
    h = section_hash(ctx.hashes["s1"], cfg)
    ctx.hashes["s6"] = h
    if not ctx.audio_wav or cfg.mode == "passthrough":
        ctx.state.mark(STAGE, h, {}, mode="passthrough" if ctx.audio_wav else "none")
        ctx.say("[green]✓ stage 6[/] audio: " + ("original audio kept untouched"
                                                if ctx.audio_wav else "no audio track"))
        return
    if ctx.state.is_done(STAGE, h):
        ctx.say("[green]✓ stage 6[/] cached mastered audio")
        return
    d = ctx.dir(STAGE)
    wav = ctx.audio_wav
    hp = f"highpass=f={cfg.highpass_hz}" if cfg.highpass_hz else ""
    dn = f"afftdn=nr={cfg.denoise_db}:nf=-35:tn=1" if cfg.denoise_db else ""
    pres = (f"equalizer=f={cfg.presence_hz}:t=q:w=1.2:g={cfg.presence_db}"
            if cfg.presence_db else "")
    rnn = rnnoise_model() if cfg.rnnoise else None
    rn = f"arnndn=m={rnn.name}:mix=0.85" if rnn else ""
    global _CWD
    _CWD = rnn.parent if rnn else None

    def chain(*xs):
        return ",".join(x for x in xs if x)

    restored = d / "restored.wav"
    use_stems = demucs_available()
    if cfg.mode == "mixed" and not use_stems:
        ctx.say("  [yellow]mixed mode: Demucs not installed (pip install -e .\\[stems]); "
                "cleaning the full mix without stem separation[/]")
    if cfg.mode == "speech" and use_stems:
        voc, bg = _demucs(ctx, wav, d)
        fc = (f"[0:a]{chain(hp, dn, rn, pres)}[v];"
              f"[1:a]highpass=f=40,volume=-15dB[b];"
              f"[v][b]amix=inputs=2:normalize=0:duration=longest")
        _ff(["-i", voc, "-i", bg, "-filter_complex", fc, "-c:a", "pcm_s24le", restored])
    elif cfg.mode == "speech":
        _ff(["-i", wav, "-af", chain(hp, dn, rn, pres), "-c:a", "pcm_s24le", restored])
    elif use_stems:  # mixed with stems
        voc, music = _demucs(ctx, wav, d)
        vg, mg = cfg.vocal_gain_db, cfg.music_gain_db
        fc = (f"[0:a]{chain(hp, dn, pres, 'acompressor=threshold=-22dB:ratio=2:attack=15:release=200')}"
              f",volume={vg}dB[v];"
              f"[1:a]highpass=f=30,afftdn=nr=6:nf=-45,volume={mg}dB[m];"
              f"[v][m]amix=inputs=2:normalize=0:duration=longest")
        _ff(["-i", voc, "-i", music, "-filter_complex", fc, "-c:a", "pcm_s24le", restored])
    else:  # mixed without stems: gentle full-mix cleanup
        gentle = f"afftdn=nr={min(cfg.denoise_db, 8)}:nf=-40" if cfg.denoise_db else ""
        _ff(["-i", wav, "-af", chain("highpass=f=30", gentle, pres), "-c:a", "pcm_s24le",
             restored])

    # mastering
    comp = ("acompressor=threshold=-18dB:ratio=2.5:attack=20:release=250:makeup=1.5"
            if cfg.compress else "")
    pre = chain(f"highpass=f={min(cfg.highpass_hz, 60)}" if cfg.highpass_hz else "", comp)
    ctx.say("  audio: measuring loudness (EBU R128 pass 1)...")
    m = _measure_loudness(restored, pre, cfg)
    ln = f"loudnorm=I={cfg.target_lufs}:TP={cfg.true_peak_db}:LRA=11"
    if m:
        ln += (f":measured_I={m['input_i']}:measured_TP={m['input_tp']}"
               f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
               f":offset={m['target_offset']}:linear=true")
    limit = 10 ** (cfg.true_peak_db / 20)
    master = d / "master.wav"
    with atomic(master) as tmp:
        _ff(["-i", restored, "-af",
             chain(pre, ln, "aresample=48000",
                   f"alimiter=limit={limit:.4f}:level=disabled:attack=5:release=50"),
             "-ar", "48000", "-c:a", "pcm_s24le", str(tmp)])
    restored.unlink(missing_ok=True)
    after = _measure_loudness(master, "", cfg)
    msg = f"{after['input_i']} LUFS, {after['input_tp']} dBTP" if after else "done"
    ctx.state.mark(STAGE, h, {"master": master}, mode=cfg.mode, stems=use_stems,
                   rnnoise=bool(rnn) and cfg.mode == "speech", loudness=after)
    ctx.say(f"[green]✓ stage 6[/] audio mastered ({cfg.mode}{', stems' if use_stems else ''}"
            f"{', RNNoise' if rnn and cfg.mode == 'speech' else ''}): {msg}")
