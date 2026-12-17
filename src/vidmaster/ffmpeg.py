"""Subprocess helpers: tool lookup, stderr capture, progress bars, cancellation,
atomic outputs."""
from __future__ import annotations

import contextlib
import os
import platform
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Iterator

from rich.console import Console
from rich.progress import (BarColumn, MofNCompleteColumn, Progress, TextColumn,
                           TimeElapsedColumn, TimeRemainingColumn)

console = Console(highlight=False)
IS_WIN = platform.system() == "Windows"
EXE = ".exe" if IS_WIN else ""
ROOT = Path(__file__).resolve().parents[2]          # project folder (has tools/)
TOOLS = Path(os.environ.get("VIDMASTER_TOOLS", ROOT / "tools"))

_log_file: Path | None = None
_active: set[subprocess.Popen] = set()
_lock = threading.Lock()


class ToolError(RuntimeError):
    pass


def set_log(path: Path | None) -> None:
    global _log_file
    _log_file = path
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    if _log_file:
        with _lock, open(_log_file, "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")


def find_tool(name: str, subdir: str | None = None, required: bool = True) -> str | None:
    """tools/<subdir>/**/name(.exe) first, then PATH."""
    env = os.environ.get(f"VIDMASTER_{name.upper().replace('-', '_')}")
    if env and Path(env).exists():
        return env
    roots = [TOOLS / subdir] if subdir else []
    roots.append(TOOLS)
    for r in roots:
        if r.is_dir():
            hits = sorted(r.rglob(name + EXE))
            if hits:
                return str(hits[0])
    p = shutil.which(name)
    if p:
        return p
    if required:
        raise ToolError(f"{name} not found. Run setup_windows.ps1, or put {name} on PATH.")
    return None


def ffmpeg() -> str:
    return find_tool("ffmpeg", "ffmpeg")


def ffprobe() -> str:
    return find_tool("ffprobe", "ffmpeg")


def _fmt(cmd: list) -> str:
    return " ".join(f'"{c}"' if (" " in str(c) or not str(c)) else str(c) for c in cmd)


def run(cmd: list, check: bool = True, cwd: Path | None = None,
        env: dict | None = None) -> subprocess.CompletedProcess:
    """Run quietly, capture output. Raises ToolError with stderr tail on failure."""
    cmd = [str(c) for c in cmd]
    log("$ " + _fmt(cmd))
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="replace", cwd=cwd, env=env,
                         **_popen_flags())
    with _lock:
        _active.add(p)
    try:
        out, err = p.communicate()
    except KeyboardInterrupt:
        _kill(p)
        raise
    finally:
        with _lock:
            _active.discard(p)
    if err.strip():
        log(err.strip()[-4000:])
    res = subprocess.CompletedProcess(cmd, p.returncode, out, err)
    if check and p.returncode != 0:
        raise ToolError(f"{Path(cmd[0]).name} failed (exit {p.returncode}):\n"
                        + err.strip()[-2500:])
    return res


def run_ffmpeg(args: list, desc: str, total_seconds: float | None = None,
               total_frames: int | None = None, check: bool = True,
               cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Run ffmpeg with a live progress bar driven by -progress."""
    cmd = [ffmpeg(), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
           "-progress", "pipe:1", "-nostats"] + [str(a) for a in args]
    log("$ " + _fmt(cmd))
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="replace", cwd=cwd, **_popen_flags())
    with _lock:
        _active.add(p)
    err_chunks: list[str] = []
    t = threading.Thread(target=lambda: err_chunks.append(p.stderr.read()), daemon=True)
    t.start()
    total = total_frames or (total_seconds or 0)
    try:
        with progress() as prog:
            task = prog.add_task(desc, total=total or None)
            for line in p.stdout:
                k, _, v = line.strip().partition("=")
                if total_frames and k == "frame" and v.isdigit():
                    prog.update(task, completed=min(int(v), total_frames))
                elif not total_frames and total_seconds and k in ("out_time_us", "out_time_ms"):
                    try:
                        prog.update(task, completed=min(int(v) / 1e6, total_seconds))
                    except ValueError:
                        pass
                elif k == "progress" and v == "end" and total:
                    prog.update(task, completed=total)
            p.wait()
    except KeyboardInterrupt:
        _kill(p)
        raise
    finally:
        with _lock:
            _active.discard(p)
    t.join(timeout=5)
    err = "".join(err_chunks)
    if err.strip():
        log(err.strip()[-4000:])
    res = subprocess.CompletedProcess(cmd, p.returncode, "", err)
    if check and p.returncode != 0:
        raise ToolError(f"ffmpeg failed during '{desc}' (exit {p.returncode}):\n"
                        + err.strip()[-2500:])
    return res


class PlainProgress:
    """Line-based progress for non-terminal use (web UI log): prints every ~5%."""

    def __init__(self):
        self.tasks: dict[int, dict] = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        for t in self.tasks.values():
            if t["total"] and t["last"] < 100:
                print(f"  {t['desc']}: 100%", flush=True)
        return False

    def add_task(self, desc, total=None, completed=0, **fields):
        k = len(self.tasks)
        self.tasks[k] = {"desc": desc, "total": total, "last": -5, "t0": time.time(),
                         "c0": completed}
        self.update(k, completed=completed, **fields)
        return k

    def update(self, k, completed=None, **fields):
        t = self.tasks[k]
        if not t["total"] or completed is None:
            return
        pct = 100.0 * completed / t["total"]
        if pct - t["last"] >= 5 or (pct >= 100 and t["last"] < 100):
            t["last"] = pct
            el = time.time() - t["t0"]
            done = completed - t["c0"]
            eta = el / done * (t["total"] - completed) if done > 0 else 0
            extra = " ".join(str(v) for v in fields.values() if v)
            print(f"  {t['desc']}: {pct:5.1f}%  {extra}  ETA {int(eta // 60)}m{int(eta % 60):02d}s",
                  flush=True)


def _plain() -> bool:
    return bool(os.environ.get("VIDMASTER_PLAIN"))


def progress():
    if _plain():
        return PlainProgress()
    return Progress(TextColumn("  [cyan]{task.description}"), BarColumn(),
                    TextColumn("{task.percentage:>5.1f}%"), TimeElapsedColumn(),
                    TextColumn("ETA"), TimeRemainingColumn(), console=console,
                    transient=False, refresh_per_second=4)


def frames_progress():
    if _plain():
        return PlainProgress()
    return Progress(TextColumn("  [cyan]{task.description}"), BarColumn(),
                    MofNCompleteColumn(), TextColumn("{task.fields[fps]}"),
                    TimeElapsedColumn(), TextColumn("ETA"), TimeRemainingColumn(),
                    console=console, refresh_per_second=2)


@contextlib.contextmanager
def atomic(path: Path) -> Iterator[Path]:
    """Yield a temp path with the same extension; rename to `path` on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    if tmp.exists():
        tmp.unlink()
    try:
        yield tmp
        if not tmp.exists():
            raise ToolError(f"expected output was not written: {tmp}")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()


def _popen_flags() -> dict:
    if IS_WIN:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _kill(p: subprocess.Popen) -> None:
    with contextlib.suppress(Exception):
        if IS_WIN:
            p.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=5)
    with contextlib.suppress(Exception):
        p.kill()


def kill_all() -> None:
    with _lock:
        procs = list(_active)
    for p in procs:
        _kill(p)


def free_bytes(path: Path) -> int:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"
