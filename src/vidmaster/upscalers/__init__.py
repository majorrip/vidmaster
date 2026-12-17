from .base import NoGPUError, Upscaler
from .lanczos import LanczosUpscaler
from .realesrgan_ncnn import RealESRGANNcnn


def get_upscaler(cfg) -> Upscaler:
    """cfg: config.Upscale"""
    if cfg.backend == "lanczos":
        return LanczosUpscaler()
    return RealESRGANNcnn(tile=cfg.tile, gpu=cfg.gpu, threads=cfg.threads)


__all__ = ["Upscaler", "NoGPUError", "LanczosUpscaler", "RealESRGANNcnn", "get_upscaler"]
