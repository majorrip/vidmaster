"""Runs the 7 stages in order. Stage 6 (audio) runs in a background thread
alongside stages 2-5."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from .config import Job
from .context import Ctx
from .ffmpeg import console, kill_all, set_log
from .stages import (s1_ingest, s2_stabilize, s3_cleanup, s4_color, s5_upscale,
                     s6_audio, s7_finish)
from .state import State

STAGE_KEYS = ["s1_ingest", "s2_stabilize", "s3_cleanup", "s4_color", "s5_upscale",
              "s6_audio", "s7_finish"]


def units(job: Job) -> list[tuple[str, list[Path]]]:
    ins = [Path(p).resolve() for p in job.ingest.inputs]
    if job.ingest.stitch and len(ins) > 1:
        return [("stitched", ins)]
    seen: dict[str, int] = {}
    out = []
    for p in ins:
        name = p.stem
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        out.append((name, [p]))
    return out


def run_job(job: Job, test: bool = False, redo_from: int | None = None) -> list[Path]:
    results = []
    for unit, inputs in units(job):
        work = (Path(job.work_dir) / job.name / (unit + ("-test" if test else ""))).resolve()
        state = State(work)
        if redo_from:
            for k in STAGE_KEYS[redo_from - 1:]:
                state.invalidate(k)
        set_log(work / "log.txt")
        ctx = Ctx(job=job, inputs=inputs, unit=unit, work=work, state=state, test=test)
        console.rule(f"[bold]{job.name} / {unit}{' (test clip)' if test else ''}")
        t0 = time.time()
        try:
            results.append(_run_unit(ctx))
        except KeyboardInterrupt:
            kill_all()
            console.print("\n[red]stopped.[/] Run the same command again to resume.")
            raise
        console.print(f"[bold green]done[/] in {time.strftime('%H:%M:%S', time.gmtime(time.time() - t0))}"
                      f" -> {results[-1]}")
    return results


def _run_unit(ctx: Ctx) -> Path:
    s1_ingest.run(ctx)
    audio_err: list[BaseException] = []

    def audio():
        try:
            s6_audio.run_stage(ctx)
        except BaseException as e:   # surfaced after stage 5
            audio_err.append(e)

    t = threading.Thread(target=audio, name="stage6-audio", daemon=True)
    t.start()
    s2_stabilize.run(ctx)
    s3_cleanup.run(ctx)
    s4_color.run_stage(ctx)
    s5_upscale.run_stage(ctx)
    t.join()
    if audio_err:
        raise RuntimeError(f"stage 6 (audio) failed: {audio_err[0]}") from audio_err[0]
    return s7_finish.run_stage(ctx)
