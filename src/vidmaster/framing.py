"""Output framing: fit / fill / cinema into a 16:9 canvas."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .config import Framing

CANVAS = {"2160p": (3840, 2160), "1080p": (1920, 1080)}


def even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


@dataclass
class Plan:
    crop: tuple[int, int, int, int] | None   # w, h, x, y in source pixels
    src_w: int                               # picture size after crop (source px)
    src_h: int
    content_w: int                           # picture size on the canvas
    content_h: int
    canvas_w: int
    canvas_h: int

    def scale_needed(self) -> float:
        return max(self.content_w / self.src_w, self.content_h / self.src_h)

    def crop_filter(self) -> list[str]:
        if not self.crop:
            return []
        w, h, x, y = self.crop
        return [f"crop={w}:{h}:{x}:{y}"]

    def place_filter(self) -> list[str]:
        """From any size of the (cropped) picture to the final canvas."""
        f = [f"scale={self.content_w}:{self.content_h}:flags=lanczos"]
        if (self.content_w, self.content_h) != (self.canvas_w, self.canvas_h):
            f.append(f"pad={self.canvas_w}:{self.canvas_h}:"
                     f"{(self.canvas_w - self.content_w) // 2}:"
                     f"{(self.canvas_h - self.content_h) // 2}:black")
        f.append("setsar=1")
        return f

    def content_for(self, resolution: str) -> tuple[int, int]:
        """Content size this plan would have on another canvas (for 2-pass)."""
        cw, ch = CANVAS[resolution]
        k = cw / self.canvas_w
        return even(self.content_w * k), even(self.content_h * k)


def plan(w: int, h: int, sar: Fraction, fr: Framing) -> Plan:
    W, H = CANVAS[fr.resolution]
    disp = w * float(sar) / h
    target = W / H
    fw = fh = 1.0
    if fr.mode == "fit":
        if disp >= target:
            cw, ch = W, even(W / disp)
        else:
            cw, ch = even(H * disp), H
    elif fr.mode == "fill":
        if disp > target:
            fw = target / disp
        else:
            fh = disp / target
        cw, ch = W, H
    else:  # cinema
        r = fr.cinema_ratio
        if disp > r:
            fw = r / disp
        else:
            fh = disp / r
        cw, ch = W, even(W / r)
    crop = None
    pw, ph = w, h
    if fw < 0.999 or fh < 0.999:
        pw, ph = even(w * fw), even(h * fh)
        crop = (pw, ph, (w - pw) // 2, (h - ph) // 2)
    return Plan(crop, pw, ph, min(cw, W), min(ch, H), W, H)
