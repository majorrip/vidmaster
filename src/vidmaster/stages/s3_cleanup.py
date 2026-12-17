"""Stage 3: pre-upscale cleanup: deflicker, deblock, temporal denoise.

No sharpening here on purpose: sharpening before AI upscaling creates halos.
The filters are applied in the stage 4 render.
"""
from __future__ import annotations

from ..config import section_hash
from ..context import Ctx

STAGE = "s3_cleanup"

DENOISE = {
    "hqdn3d": {"light": "hqdn3d=1.5:1.2:3:2.5", "medium": "hqdn3d=3:2.5:6:5",
               "strong": "hqdn3d=5:4:9:8"},
    "atadenoise": {"light": "atadenoise=0a=0.02:0b=0.04:1a=0.02:1b=0.04:2a=0.02:2b=0.04:s=5",
                   "medium": "atadenoise=s=9", "strong": "atadenoise=0a=0.04:0b=0.08:"
                   "1a=0.04:1b=0.08:2a=0.04:2b=0.08:s=15"},
    "nlmeans": {"light": "nlmeans=s=1.5:p=7:r=9", "medium": "nlmeans=s=3:p=7:r=13",
                "strong": "nlmeans=s=5:p=7:r=15"},
}
DEBLOCK = {"light": "deblock=filter=weak:block=8",
           "medium": "deblock=filter=strong:block=8"}


def filters(ctx: Ctx) -> list[str]:
    c = ctx.job.cleanup
    f = []
    if c.deflicker:
        f.append(f"deflicker=size={c.deflicker_size}:mode=pm")
    if c.deblock != "off":
        f.append(DEBLOCK[c.deblock])
    if c.denoise != "off":
        f.append(DENOISE[c.denoise_filter][c.denoise])
    return f


def run(ctx: Ctx) -> None:
    h = section_hash(ctx.hashes["s2"], ctx.job.cleanup)
    ctx.hashes["s3"] = h
    ctx.state.mark(STAGE, h, {}, filters=filters(ctx))
    f = filters(ctx)
    ctx.say("[green]✓ stage 3[/] cleanup: " + (", ".join(x.split("=")[0] for x in f) or "none"))
