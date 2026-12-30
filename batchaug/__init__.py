from .base import BatchDictTransform, BatchTransform
from .compose import Compose
from ._backend import get_backend, resolve_backend, set_backend

# Transform names that are dispatched to the active backend
_TRANSFORM_NAMES = [
    "DivisiblePad",
    "DivisiblePadd",
    "Rand3DElastic",
    "Rand3DElasticd",
    "RandAffine",
    "RandAffined",
    "RandAxisFlip",
    "RandAxisFlipd",
    "RandBiasField",
    "RandBiasFieldd",
    "RandFlip",
    "RandFlipd",
    "RandGibbsNoise",
    "RandGibbsNoised",
    "ScaleIntensity",
    "ScaleIntensityd",
    "RandAdjustContrast",
    "RandAdjustContrastd",
    "RandGaussianNoise",
    "RandGaussianNoised",
    "RandGaussianSmooth",
    "RandGaussianSmoothd",
    "RandGaussianSharpen",
    "RandGaussianSharpend",
    "RandRicianNoise",
    "RandRicianNoised",
    "RandRotate",
    "RandRotated",
    "RandRotate90",
    "RandRotate90d",
    "RandScaleIntensity",
    "RandScaleIntensityd",
    "RandScaleIntensityFixedMean",
    "RandScaleIntensityFixedMeand",
    "RandShiftIntensity",
    "RandShiftIntensityd",
    "RandSimulateLowResolution",
    "RandSimulateLowResolutiond",
    "RandStdShiftIntensity",
    "RandStdShiftIntensityd",
    "RandConv",
    "RandConvd",
    "RandZoom",
    "RandZoomd",
]

# Transforms with a Triton version that the "auto" backend does not use, because
# cuDNN's conv3d is usually faster.
_AUTO_USES_PYTORCH = {
    "RandGaussianSmooth",
    "RandGaussianSmoothd",
    "RandGaussianSharpen",
    "RandGaussianSharpend",
}

__all__ = [
    "BatchTransform",
    "BatchDictTransform",
    "Compose",
    "set_backend",
    "get_backend",
    "resolve_backend",
    *_TRANSFORM_NAMES,
]


def __getattr__(name: str):
    if name in _TRANSFORM_NAMES:
        backend = resolve_backend()
        if get_backend() == "auto" and name in _AUTO_USES_PYTORCH:
            backend = "pytorch"
        if backend == "triton":
            from . import triton as _mod
        else:
            from . import pytorch as _mod
        # Not cached in globals(), so that set_backend() affects later accesses
        return getattr(_mod, name)
    raise AttributeError(f"module 'batchaug' has no attribute {name!r}")
