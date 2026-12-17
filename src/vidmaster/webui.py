"""Small local web UI (Gradio). Start with:  vidmaster ui   -> http://127.0.0.1:7860

It edits a job file, runs the test clip or the full render as a background
process (same as the CLI, so resume works the same way), streams the log, and
shows the QA snapshots and the result.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # stay fully local
import gradio as gr  # noqa: E402

from .config import Job, TestClip, parse_ts
from .ffmpeg import _kill, _popen_flags, ffmpeg, run

_proc: subprocess.Popen | None = None
_lock = threading.Lock()


# ----------------------------------------------------------------- job <-> form
FIELDS = [
    # (key path, label, kind, choices / range)
    ("framing.resolution", "Output resolution", "dd", ["2160p", "1080p"]),
    ("framing.mode", "Framing (fit = bars, fill = crop, cinema = letterbox)", "dd",
     ["fit", "fill", "cinema"]),
    ("framing.cinema_ratio", "Cinema ratio", "num", (1.78, 3.0)),
    ("upscale.backend", "Upscaler", "dd", ["realesrgan-ncnn", "lanczos"]),
    ("upscale.model", "AI model", "dd", ["realesr-animevideov3", "realesrgan-x4plus",
                                         "realesrgan-x4plus-anime"]),
    ("upscale.two_pass_to_4k", "Two AI passes (1080p, then 4K)", "chk", None),
    ("upscale.tile", "Tile size (auto, or 0/128/256/400)", "txt", None),
    ("upscale.chunk_seconds", "Chunk length (s)", "num", (2, 600)),
    ("stabilize.enabled", "Stabilize (2-pass vid.stab)", "chk", None),
    ("stabilize.shakiness", "Shakiness", "slider", (1, 10, 1)),
    ("stabilize.smoothing", "Smoothing (frames)", "slider", (1, 100, 1)),
    ("cleanup.deflicker", "Deflicker", "chk", None),
    ("cleanup.deblock", "Deblock", "dd", ["off", "light", "medium"]),
    ("cleanup.denoise", "Denoise strength", "dd", ["off", "light", "medium", "strong"]),
    ("cleanup.denoise_filter", "Denoise filter", "dd", ["hqdn3d", "atadenoise", "nlmeans"]),
    ("color.enabled", "Color correction", "chk", None),
    ("color.auto_levels", "Auto levels", "chk", None),
    ("color.gamma", "Gamma", "slider", (0.5, 2.0, 0.01)),
    ("color.contrast", "Contrast", "slider", (0.5, 2.0, 0.01)),
    ("color.saturation", "Saturation", "slider", (0.0, 2.0, 0.01)),
    ("color.intermediate", "Intermediate", "dd", ["ffv1", "hevc_vlossless"]),
    ("audio.mode", "Audio", "dd", ["passthrough", "speech", "mixed"]),
    ("audio.target_lufs", "Loudness target (LUFS)", "slider", (-24, -9, 1)),
    ("audio.denoise_db", "Audio denoise (dB)", "slider", (0, 40, 1)),
    ("audio.presence_db", "Presence boost (dB)", "slider", (-6, 6, 0.5)),
    ("output.codec", "Video codec", "dd", ["hevc10", "h264"]),
    ("output.encoder", "Encoder (nvenc = your RTX GPU)", "dd", ["cpu", "nvenc", "qsv", "amf"]),
    ("output.crf", "Quality (CRF/CQ, lower = better)", "slider", (10, 28, 1)),
    ("output.grain_percent", "Film grain %", "slider", (0, 3, 0.1)),
]


def _get(d: dict, path: str):
    for k in path.split("."):
        d = d[k]
    return d


def _set(d: dict, path: str, v):
    ks = path.split(".")
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = v


def _component(label, kind, opt, value):
    if kind == "dd":
        return gr.Dropdown(opt, value=value, label=label)
    if kind == "chk":
        return gr.Checkbox(value=value, label=label)
    if kind == "slider":
        lo, hi, st = opt
        return gr.Slider(lo, hi, value=value, step=st, label=label)
    if kind == "num":
        return gr.Number(value=value, label=label)
    return gr.Textbox(value=str(value), label=label)


def _default_job() -> dict:
    return json.loads(Job(name="my_video", ingest={"inputs": ["video.mp4"],
                                                    "test_clip": TestClip()}).model_dump_json())


def build_job(base_json: str, name, inputs_text, stitch, tc_start, tc_secs, blends_text,
              *vals) -> tuple[dict, str]:
    data = json.loads(base_json) if base_json.strip() else _default_job()
    data["name"] = name.strip() or "my_video"
    ins = [l.strip().strip('"') for l in (inputs_text or "").splitlines() if l.strip()]
    if not ins:
        raise ValueError("Add at least one video path in the 'Input videos' box "
                         r"(e.g. D:\Videos\holiday.mp4).")
    missing = [p for p in ins if not Path(p).is_file()]
    if missing:
        raise ValueError("These files were not found: " + ", ".join(missing))
    data.setdefault("ingest", {})
    data["ingest"]["inputs"] = ins
    data["ingest"]["stitch"] = bool(stitch)
    data["ingest"]["test_clip"] = {"start": tc_start or "00:00:30",
                                   "seconds": float(tc_secs or 15)}
    for (path, _, kind, _), v in zip(FIELDS, vals):
        if path == "upscale.tile":
            v = "auto" if str(v).strip() in ("", "auto") else int(v)
        elif kind == "num" and path.endswith("chunk_seconds"):
            v = int(v)
        elif kind == "slider" and isinstance(v, float) and v.is_integer() and \
                path in ("stabilize.shakiness", "stabilize.smoothing", "output.crf"):
            v = int(v)
        _set(data, path, v)
    blends = []
    for line in (blends_text or "").splitlines():
        parts = [p.strip() for p in re.split(r"[,\s]+", line.strip()) if p.strip()]
        if len(parts) >= 2:
            blends.append({"start": parts[0], "end": parts[1],
                           "opacity": float(parts[2]) if len(parts) > 2 else 0.25})
    data["blend_overrides"] = blends
    job = Job.model_validate(data)          # raises with a readable message
    return json.loads(job.model_dump_json()), job.model_dump_json(indent=2)


def load_into_form(path: str):
    p = Path(path.strip().strip('"'))
    data = json.loads(p.read_text(encoding="utf-8"))
    Job.model_validate(data)
    ing = data.get("ingest", {})
    tc = ing.get("test_clip") or {}
    full = json.loads(Job.model_validate(data).model_dump_json())
    vals = [_get(full, f[0]) for f in FIELDS]
    blends = "\n".join(f"{b['start']}, {b['end']}, {b.get('opacity', 0.25)}"
                       for b in full.get("blend_overrides", []))
    return ([json.dumps(data, indent=2), full["name"],
             "\n".join(str(x) for x in ing.get("inputs", [])), ing.get("stitch", False),
             tc.get("start", "00:00:30"), tc.get("seconds", 15), blends] + vals
            + [f"Loaded {p}"])


# ----------------------------------------------------------------- actions
def _job_file(path_text: str) -> Path:
    p = Path((path_text or "jobs/my_video.json").strip().strip('"'))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save(job_path, *form):
    try:
        data, text = build_job(*form)
    except Exception as e:
        return gr.update(), f"Not saved: {e}"
    p = _job_file(job_path)
    # keep inputs relative to the job file when possible
    p.write_text(text, encoding="utf-8")
    return text, f"Saved {p.resolve()}"


def run_cli(kind: str, job_path, *form):
    global _proc
    try:
        data, text = build_job(*form)
    except Exception as e:
        yield f"Job is not valid:\n{e}", None, [], ""
        return
    p = _job_file(job_path)
    p.write_text(text, encoding="utf-8")
    with _lock:
        if _proc and _proc.poll() is None:
            yield "A render is already running. Press Stop first.", None, [], ""
            return
        env = dict(os.environ, VIDMASTER_PLAIN="1", PYTHONIOENCODING="utf-8",
                   NO_COLOR="1", COLUMNS="120")
        cmd = [sys.executable, "-m", "vidmaster", kind, str(p)]
        _proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", env=env,
                                 **_popen_flags())
    lines: list[str] = [f"$ vidmaster {kind} {p}"]
    for line in _proc.stdout:
        lines.append(line.rstrip())
        yield "\n".join(lines[-400:]), None, [], ""
    _proc.wait()
    job = Job.load(p)
    out, gallery, rep = _latest_outputs(job, test=(kind == "test-clip"))
    lines.append("finished" if _proc.returncode == 0 else f"exit code {_proc.returncode}")
    yield "\n".join(lines[-400:]), out, gallery, rep


def stop():
    with _lock:
        if _proc and _proc.poll() is None:
            _kill(_proc)
            return "Stopped. Start again to resume from the last finished step."
    return "Nothing is running."


def _latest_outputs(job: Job, test: bool):
    base = Path(job.work_dir) / job.name
    reps = sorted(base.glob("*-test/qa/report.html" if test else "*/qa/report.html"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    reps = [r for r in reps if test or not r.parent.parent.name.endswith("-test")]
    gallery, rep = [], ""
    if reps:
        rep = str(reps[0].resolve())
        gallery = [(str(p), p.stem) for p in sorted(reps[0].parent.glob("crop_*.png"))]
    outs = sorted(Path(job.output.out_dir).glob(f"{job.name}*.mp4"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    return (str(outs[0]) if outs else None), gallery, rep


def grab_frame(inputs_text, at):
    ins = [l.strip().strip('"') for l in (inputs_text or "").splitlines() if l.strip()]
    if not ins:
        return None, "Add a video path first."
    out = Path(tempfile.gettempdir()) / "vidmaster_preview.png"
    try:
        t = parse_ts(at or "0")
        run([ffmpeg(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-ss", f"{t}",
             "-i", ins[0], "-frames:v", "1", out])
    except Exception as e:
        return None, f"Could not read a frame: {e}"
    return str(out), "Frame grabbed. Use its pixel coordinates for the crop rectangle in the JSON."


# ----------------------------------------------------------------- layout
def build() -> gr.Blocks:
    d = _default_job()
    with gr.Blocks(title="vidmaster") as ui:
        gr.Markdown("## vidmaster: restore, upscale and master your own videos")
        with gr.Row():
            job_path = gr.Textbox("jobs/my_video.json", label="Job file", scale=3)
            load_btn = gr.Button("Load", scale=1)
            save_btn = gr.Button("Save", scale=1)
        status = gr.Markdown()
        with gr.Tabs():
            with gr.Tab("Job"):
                with gr.Row():
                    name = gr.Textbox(d["name"], label="Job name")
                    stitch = gr.Checkbox(False, label="Join all inputs into one video")
                inputs = gr.Textbox("", lines=3, label="Input videos (full paths, one per line)",
                                    placeholder=r"C:\Videos\holiday.mp4")
                with gr.Row():
                    tc_start = gr.Textbox("00:00:30", label="Test clip start (HH:MM:SS)")
                    tc_secs = gr.Number(15, label="Test clip seconds")
                comps = []
                groups = [("Framing & upscaling", ("framing.", "upscale.")),
                          ("Stabilize & cleanup", ("stabilize.", "cleanup.")),
                          ("Color", ("color.",)), ("Audio", ("audio.",)),
                          ("Output", ("output.",))]
                by_path = {}
                for title, prefixes in groups:
                    with gr.Accordion(title, open=title.startswith("Framing")):
                        with gr.Row():
                            for path, label, kind, opt in FIELDS:
                                if path.startswith(prefixes):
                                    by_path[path] = _component(label, kind, opt, _get(d, path))
                comps = [by_path[f[0]] for f in FIELDS]
                blends = gr.Textbox("", lines=3, label="Blend-back shots: start, end, opacity "
                                    "(one per line, e.g. 00:04:12, 00:04:18, 0.3)")
                with gr.Accordion("Advanced: full job JSON (crop rectangle, colour balance, "
                                  "VRAM tile, etc.)", open=False):
                    raw = gr.Code(json.dumps(d, indent=2), language="json", label="job.json")
            with gr.Tab("Preview frame"):
                with gr.Row():
                    at = gr.Textbox("00:00:30", label="Time")
                    grab = gr.Button("Grab frame")
                frame = gr.Image(label="Source frame", type="filepath")
                frame_msg = gr.Markdown()
        form = [raw, name, inputs, stitch, tc_start, tc_secs, blends] + comps
        with gr.Row():
            test_btn = gr.Button("Run test clip", variant="primary")
            run_btn = gr.Button("Full render")
            stop_btn = gr.Button("Stop", variant="stop")
        log = gr.Textbox(label="Log", lines=18, max_lines=18, autoscroll=True)
        with gr.Row():
            video = gr.Video(label="Result")
            gallery = gr.Gallery(label="QA: before (left) / after (right), 100% crops",
                                 columns=2, height=420)
        report = gr.Textbox(label="QA report file (open in your browser)")

        save_btn.click(save, [job_path] + form, [raw, status])
        load_btn.click(load_into_form, [job_path], form + [status])
        def do_test(jp, *f):
            yield from run_cli("test-clip", jp, *f)

        def do_run(jp, *f):
            yield from run_cli("run", jp, *f)

        test_btn.click(do_test, [job_path] + form, [log, video, gallery, report])
        run_btn.click(do_run, [job_path] + form, [log, video, gallery, report])
        stop_btn.click(stop, None, status)
        grab.click(grab_frame, [inputs, at], [frame, frame_msg])
    return ui


def launch(port: int = 7860) -> None:
    ui = build()
    ui.queue().launch(server_name="127.0.0.1", server_port=port, inbrowser=True,
                      share=False)
