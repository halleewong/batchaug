"""CPU fallback for the Triton backend.

Triton kernels require CUDA. When a Compose is run on a non-CUDA tensor while
the Triton backend is active, every transform must transparently fall back to
its pure-PyTorch implementation instead of launching a kernel on a CPU pointer
(which raises "Pointer argument ... cannot be accessed from Triton").

These tests construct the Triton transform classes directly (independent of the
global backend setting) and run on CPU, so they require no GPU.
"""
from __future__ import annotations

import torch

from batchaug.compose import Compose
from batchaug.pytorch.geometric.affine import RandAffined
from batchaug.pytorch.geometric.flip import RandAxisFlipd

# Triton (CUDA-only) intensity transforms — the ones that crashed on CPU.
from batchaug.triton.intensity.bias_field import RandBiasFieldd as TBias
from batchaug.triton.intensity.contrast import RandAdjustContrastd as TContrast
from batchaug.triton.intensity.scale_shift import RandScaleIntensityd as TScale
from batchaug.triton.intensity.rician_noise import RandRicianNoised as TRician

# Pure-PyTorch counterparts, for the equivalence check.
from batchaug.pytorch.intensity.bias_field import RandBiasFieldd as PTBias
from batchaug.pytorch.intensity.contrast import RandAdjustContrastd as PTContrast


def _cpu_task(B=2, C=1, s=20):
    torch.manual_seed(0)
    return {
        "vol": torch.rand(B, C, s, s, s),
        "seg": torch.randint(0, 3, (B, C, s, s, s)).float(),
    }


def test_triton_intensity_transforms_run_on_cpu():
    """Transforms whose only real impl is a Triton kernel must not crash on CPU."""
    assert "triton" in TBias(keys=["vol"]).transform.__class__.__module__

    augs = Compose([
        TBias(keys=["vol"], prob=1.0),
        TContrast(keys=["vol"], prob=1.0),
        TScale(keys=["vol"], prob=1.0),
        TRician(keys=["vol"], prob=1.0),
    ])
    out = augs(_cpu_task())
    assert out["vol"].device.type == "cpu"
    assert torch.isfinite(out["vol"]).all()


def test_mixed_intensity_and_geometric_lazy_on_cpu():
    """Lazy fusion (grid_sample) plus a Triton intensity transform on CPU."""
    augs = Compose([
        RandAffined(keys=["vol", "seg"], prob=1.0),
        TBias(keys=["vol"], prob=1.0),
        RandAxisFlipd(keys=["vol", "seg"], prob=1.0),
    ], lazy=True)
    out = augs(_cpu_task())
    assert out["vol"].device.type == "cpu"
    assert out["seg"].shape == out["vol"].shape
    assert torch.isfinite(out["vol"]).all()


def test_cpu_fallback_matches_pytorch_backend_bitexact():
    """CPU fallback must route through the identical pure-PyTorch code."""
    base = torch.rand(2, 1, 18, 18, 18)

    torch.manual_seed(123)
    triton_out = Compose([
        TBias(keys=["vol"], prob=1.0),
        TContrast(keys=["vol"], prob=1.0),
    ])({"vol": base.clone()})

    torch.manual_seed(123)
    pt_out = Compose([
        PTBias(keys=["vol"], prob=1.0),
        PTContrast(keys=["vol"], prob=1.0),
    ])({"vol": base.clone()})

    assert torch.equal(triton_out["vol"], pt_out["vol"])


def test_fallback_flag_tracks_device():
    """The per-call flag is set once from the input device, both directions."""
    augs = Compose([TBias(keys=["vol"], prob=1.0)])
    inner = augs.transforms[0].transform

    augs({"vol": torch.rand(1, 1, 8, 8, 8)})  # CPU
    assert inner._use_pytorch_fallback is True

    if torch.cuda.is_available():
        augs({"vol": torch.rand(1, 1, 8, 8, 8, device="cuda")})
        assert inner._use_pytorch_fallback is False
