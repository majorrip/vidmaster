"""Command line: vidmaster doctor | init-job | test-clip | run | ui"""
from __future__ import annotations

import re
import webbrowser
from pathlib import Path
from typing import Optional

import typer

from .config import Ingest, Job, TestClip
from .ffmpeg import ToolError, console

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Restore, AI-upscale and master your own videos to 4K/1080p.")


@app.command()
def doctor():
    """Check ffmpeg, Real-ESRGAN, GPU, optional extras and disk space."""
    from .doctor import doctor as _d
    raise typer.Exit(0 if _d() else 1)


@app.command("init-job")
def init_job(videos: list[Path] = typer.Argument(..., exists=True, dir_okay=False),
             out: Path = typer.Option(None, "-o", "--out", help="job file to write"),
             name: str = typer.Option(None, help="job name (default: first file name)"),
             stitch: bool = typer.Option(False, help="join the files into one video"),
             mode: str = typer.Option("fit", help="fit | fill | cinema"),
             resolution: str = typer.Option("2160p", help="2160p | 1080p")):
    """Create a job file with sensible defaults for these videos."""
    from .probe import probe
    name = name or re.sub(r"[^\w .\-]", "_", videos[0].stem)
    out = out or Path("jobs") / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    base = out.resolve().parent
    rel = []
    for v in videos:
        try:
            rel.append(Path(v.resolve().relative_to(base)))
        except ValueError:
            rel.append(v.resolve())
    job = Job(name=name, ingest=Ingest(inputs=rel, stitch=stitch,
                                       test_clip=TestClip()),
              work_dir=Path("work"),
              output={"out_dir": "output"}, framing={"mode": mode, "resolution": resolution})
    info = probe(videos[0])
    if info.duration and info.duration < 60:
        job.ingest.test_clip.start = "00:00:00"
    if info.width * info.height >= 1920 * 1080:
        job.upscale.model = "realesr-animevideov3"
    long = info.duration > 20 * 60
    if long:
        job.color.intermediate = "hevc_vlossless"
    job.save(out)
    console.print(f"wrote {out}")
    console.print(f"  source: {info.width}x{info.height} @ {float(info.fps_f):.3f} fps, "
                  f"{info.duration / 60:.1f} min" + (" (VFR)" if info.vfr else ""))
    if long:
        console.print("  long video: using near-lossless HEVC intermediates to save disk space")
    console.print(f"next: vidmaster test-clip {out}")


def _load(job: Path) -> Job:
    try:
        return Job.load(job)
    except Exception as e:
        console.print(f"[red]invalid job file:[/] {e}")
        raise typer.Exit(2)


@app.command("test-clip")
def test_clip(job: Path = typer.Argument(..., exists=True),
              start: Optional[str] = typer.Option(None, help="HH:MM:SS or seconds"),
              seconds: Optional[float] = typer.Option(None, help="length, default 15"),
              redo_from: Optional[int] = typer.Option(None, min=1, max=7,
                                                      help="force re-run from this stage"),
              open_report: bool = typer.Option(False, "--open", help="open the QA report")):
    """Run all 7 stages on a short clip to tune settings quickly."""
    from .runner import run_job
    j = _load(job)
    tc = j.ingest.test_clip or TestClip()
    if start is not None:
        tc.start = start
    if seconds is not None:
        tc.seconds = seconds
    j.ingest.test_clip = tc
    _go(lambda: run_job(j, test=True, redo_from=redo_from), j, open_report)


@app.command()
def run(job: Path = typer.Argument(..., exists=True),
        redo_from: Optional[int] = typer.Option(None, min=1, max=7,
                                                help="force re-run from this stage"),
        open_report: bool = typer.Option(False, "--open", help="open the QA report")):
    """Full render. Re-run the same command to resume after a stop or crash."""
    from .runner import run_job
    j = _load(job)
    _go(lambda: run_job(j, test=False, redo_from=redo_from), j, open_report)


def _go(fn, job: Job, open_report: bool):
    try:
        outs = fn()
    except KeyboardInterrupt:
        raise typer.Exit(130)
    except (ToolError, RuntimeError, ValueError, OSError) as e:
        console.print(f"[red]failed:[/] {e}")
        console.print("Details are in the log.txt in the work folder. "
                      "Re-run the same command to resume.")
        raise typer.Exit(1)
    if open_report:
        for o in outs:
            rep = Path(job.work_dir) / job.name
            for r in rep.rglob("report.html"):
                webbrowser.open(r.resolve().as_uri())


@app.command()
def ui(port: int = typer.Option(7860, help="port on 127.0.0.1")):
    """Start the local web UI (http://127.0.0.1:7860)."""
    try:
        from .webui import launch
    except ImportError:
        console.print("[red]Gradio is not installed.[/] Run: pip install -e .\\[ui]")
        raise typer.Exit(1)
    launch(port=port)


def main():
    app()


if __name__ == "__main__":
    main()
