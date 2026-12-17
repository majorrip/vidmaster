"""QA report: before/after snapshots at 100% crop plus full frames, as HTML.

"Before" is the stage 4 master resized to the same canvas with plain Lanczos,
so the comparison shows exactly what the AI changed (and where it may have
invented detail on faces or text).
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from ..ffmpeg import ffmpeg, run


def _times(duration: float, n: int) -> list[float]:
    if n <= 0 or duration <= 0:
        return []
    if duration < 1:
        return [duration / 2]
    a, b = duration * 0.05, duration * 0.95
    if n == 1:
        return [duration / 2]
    return [a + (b - a) * k / (n - 1) for k in range(n)]


def build_report(ctx, final: Path, inter: Path, plan) -> Path:
    d = ctx.dir("qa")
    for old in d.glob("*.png"):
        old.unlink()
    W, H = plan.canvas_w, plan.canvas_h
    cw, ch = W // 4, H // 4                     # 100% crop window (960x540 at 4K)
    # crop around the centre of the picture, a little above centre (faces)
    cx = (W - cw) // 2
    cy = max(0, (H - ch) // 2 - H // 12)
    place = ",".join(plan.crop_filter() + plan.place_filter())
    rows = []
    for k, t in enumerate(_times(ctx.video.duration, ctx.job.qa_snapshots), 1):
        crop_png = d / f"crop_{k:02d}.png"
        full_png = d / f"full_{k:02d}.png"
        fc = (f"[0:v]{place},format=rgb24,split[bf][bc];"
              f"[1:v]format=rgb24,split[af][ac];"
              f"[bc]crop={cw}:{ch}:{cx}:{cy}[b1];[ac]crop={cw}:{ch}:{cx}:{cy}[a1];"
              f"[b1][a1]hstack[c];"
              f"[bf]scale=960:-2[b2];[af]scale=960:-2[a2];[b2][a2]hstack[f]")
        res = run([ffmpeg(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
                   "-ss", f"{t:.3f}", "-i", inter, "-ss", f"{t:.3f}", "-i", final,
                   "-filter_complex", fc, "-map", "[c]", "-frames:v", "1", crop_png,
                   "-map", "[f]", "-frames:v", "1", full_png], check=False)
        if res.returncode == 0:
            rows.append((t + ctx.offset, crop_png.name, full_png.name))
    meta = {
        "output": str(final), "canvas": f"{W}x{H}",
        "picture": f"{plan.content_w}x{plan.content_h}", "framing": ctx.job.framing.mode,
        "upscaler": ctx.state.get("s5_upscale").get("backend"),
        "model": ctx.job.upscale.model,
        "ai_passes": ctx.state.get("s5_upscale").get("passes"),
        "audio": ctx.state.get("s6_audio").get("mode"),
        "loudness": ctx.state.get("s6_audio").get("loudness"),
    }

    def ts(x):
        return f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{x % 60:06.3f}"

    body = "".join(
        f"<section><h2>{ts(t)}</h2><p>100% crop: left = before (Lanczos), right = after "
        f"(AI)</p><a href='{c}'><img src='{c}'></a><p>Full frame</p>"
        f"<a href='{f}'><img src='{f}'></a></section>" for t, c, f in rows)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>QA report - {html.escape(Path(final).name)}</title>
<style>body{{font-family:system-ui,sans-serif;background:#111;color:#ddd;margin:24px}}
img{{max-width:100%;border:1px solid #333}}section{{margin:32px 0}}
pre{{background:#1b1b1b;padding:12px;overflow:auto}}h2{{color:#fff}}</style></head>
<body><h1>QA report</h1><pre>{html.escape(json.dumps(meta, indent=2, default=str))}</pre>
<p>Look for faces, text and fine patterns that changed shape between left and right.
To soften a bad shot, add it to <code>blend_overrides</code> in the job file and re-run:
only stage 7 is redone.</p>{body}</body></html>"""
    out = d / "report.html"
    out.write_text(page, encoding="utf-8")
    return out
