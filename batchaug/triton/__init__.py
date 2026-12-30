# Triton backend for batchaug.
# Transforms with Triton kernels override apply(); others re-export from pytorch.
from ..pytorch import *  # noqa: F401, F403
from ..pytorch import __all__

# Override with every Triton version. The "auto" backend uses PyTorch for the ones
# where cuDNN is faster (see _AUTO_USES_PYTORCH in batchaug/__init__.py).
from .intensity.contrast import (  # noqa: F811
    RandAdjustContrast,
    RandAdjustContrastd,
    ScaleIntensity,
    ScaleIntensityd,
)
from .intensity.bias_field import RandBiasField, RandBiasFieldd  # noqa: F811
from .intensity.scale_shift import (  # noqa: F811
    RandScaleIntensity,
    RandScaleIntensityd,
    RandShiftIntensity,
    RandShiftIntensityd,
    RandStdShiftIntensity,
    RandStdShiftIntensityd,
    RandScaleIntensityFixedMean,
    RandScaleIntensityFixedMeand,
)
from .intensity.rician_noise import RandRicianNoise, RandRicianNoised  # noqa: F811
from .intensity.sharpen import RandGaussianSharpen, RandGaussianSharpend  # noqa: F811
from .intensity.smooth import RandGaussianSmooth, RandGaussianSmoothd  # noqa: F811

# NOTE: RandFlip, RandRotate, RandZoom use grid_sample / torch.flip and do
# not benefit from Triton kernels — re-exported from pytorch above.
