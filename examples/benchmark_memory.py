"""Benchmark peak GPU memory: batchaug vs MONAI per-sample loop vs TorchIO v2 batched.

Measures the peak memory *allocated* during a forward pass, as the median of 20 calls
(excluding the input tensors themselves). CPU memory is not counted.

TorchIO transforms run with copy=False. TorchIO's default (copy=True) also
deep-copies the input. Transforms without a TorchIO counterpart show "-".

Requires TorchIO v2: pip install --pre torchio==2.0.0a2

Usage:
    conda run -n batchaug python examples/benchmark_memory.py 2>&1 | tee examples/benchmark_memory.log
    conda run -n batchaug python examples/benchmark_memory.py --batch_size 4
    conda run -n batchaug python examples/benchmark_memory.py --spatial_sizes 64 128 --channels 1 4
    conda run -n batchaug python examples/benchmark_memory.py --dtype bfloat16  # BatchAug only
"""

import argparse
import math
import statistics
import sys

import torch
import monai.transforms
import torchio as tio

import batchaug
from benchmark_torchio import make_tio_batch

REPEATS = 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def measure_peak_mb(fn):
    """Return the median over REPEATS calls of peak GPU memory above baseline (MB).

    The peak of some transforms depends on the sampled parameters, so one call
    is not enough.
    """
    peaks = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        fn()
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - baseline)
    return statistics.median(peaks) / (1024 * 1024)


def monai_per_sample_loop(monai_transform, batch, keys):
    """Run MONAI transform in a per-sample loop (the old approach)."""
    B = batch[keys[0]].shape[0]
    results = {k: [] for k in keys}
    for i in range(B):
        sample = {k: batch[k][i] for k in keys}
        out = monai_transform(sample)
        for k in keys:
            results[k].append(out[k])
    return {k: torch.stack(v, dim=0) for k, v in results.items()}


def measure_monai(monai_transform, batch, keys):
    """Return MONAI's peak MB, or "-" for non-float32 inputs.

    Some MONAI transforms fail on bfloat16 and most return float32, so the
    comparison is only meaningful for float32.
    """
    if batch[keys[0]].dtype != torch.float32:
        return "-"
    monai_per_sample_loop(monai_transform, batch, keys)
    return measure_peak_mb(lambda: monai_per_sample_loop(monai_transform, batch, keys))


def try_allocate(B, C, S):
    """Check if we can allocate the tensors without OOM."""
    nelems = B * C * S * S * S
    bytes_needed = nelems * 4 * 3  # vol + seg + headroom
    free, _ = torch.cuda.mem_get_info()
    return bytes_needed < free * 0.8


def input_size_mb(B, C, S, dtype, n_tensors=1):
    """Size of input tensor(s) in MB."""
    return n_tensors * B * C * S * S * S * dtype.itemsize / (1024 * 1024)


# ---------------------------------------------------------------------------
# Per-transform benchmark runners
# Each returns (monai_peak_mb, ba_peak_mb, input_mb)
# ---------------------------------------------------------------------------

def bench_one_scale_intensity_cw(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.ScaleIntensityd(keys=["vol"], channel_wise=True)
    # Warmup
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.ScaleIntensityd(keys=["vol"], channel_wise=True)
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_scale_intensity_global(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.ScaleIntensityd(keys=["vol"], channel_wise=False)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.ScaleIntensityd(keys=["vol"], channel_wise=False)
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_axis_flip(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    seg = torch.randint(0, 5, (B, C, S, S, S), device="cuda").to(dtype)
    batch = {"vol": vol, "seg": seg}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=2)

    ba_t = batchaug.RandAxisFlipd(keys=["vol", "seg"], prob=1.0)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandAxisFlipd(keys=["vol", "seg"], prob=1.0)
    monai_mb = measure_monai(monai_t, batch, ["vol", "seg"])

    del vol, seg, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_rotate90(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    seg = torch.randint(0, 5, (B, C, S, S, S), device="cuda").to(dtype)
    batch = {"vol": vol, "seg": seg}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=2)

    ba_t = batchaug.RandRotate90d(
        keys=["vol", "seg"], prob=1.0, max_k=3, spatial_axes=(0, 1)
    )
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandRotate90d(
        keys=["vol", "seg"], prob=1.0, max_k=3, spatial_axes=(0, 1)
    )
    monai_mb = measure_monai(monai_t, batch, ["vol", "seg"])

    del vol, seg, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_gaussian_noise(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandGaussianNoised(
        keys=["vol"], prob=1.0, mean=0.0, std=0.5
    )
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandGaussianNoised(
        keys=["vol"], prob=1.0, mean=0.0, std=0.5
    )
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_adjust_contrast(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandAdjustContrastd(keys=["vol"], prob=1.0, gamma=(0.5, 4.5))
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandAdjustContrastd(keys=["vol"], prob=1.0, gamma=(0.5, 4.5))
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_gaussian_smooth(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandGaussianSmoothd(keys=["vol"], prob=1.0)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandGaussianSmoothd(keys=["vol"], prob=1.0)
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_gaussian_sharpen(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandGaussianSharpend(keys=["vol"], prob=1.0)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandGaussianSharpend(keys=["vol"], prob=1.0)
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_simulate_low_resolution(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandSimulateLowResolutiond(keys=["vol"], prob=1.0, zoom_range=(0.5, 1.0))
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandSimulateLowResolutiond(keys=["vol"], prob=1.0, zoom_range=(0.5, 1.0))
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_bias_field(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandBiasFieldd(keys=["vol"], prob=1.0, degree=3, coeff_range=(0.0, 0.1))
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandBiasFieldd(keys=["vol"], prob=1.0, degree=3, coeff_range=(0.0, 0.1))
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_gibbs_noise(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandGibbsNoised(keys=["vol"], prob=1.0, alpha=(0.0, 1.0))
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandGibbsNoised(keys=["vol"], prob=1.0, alpha=(0.0, 1.0))
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_affine(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    seg = torch.randint(0, 5, (B, C, S, S, S), device="cuda").to(dtype)
    batch = {"vol": vol, "seg": seg}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=2)

    ba_t = batchaug.RandAffined(
        keys=["vol", "seg"], prob=1.0,
        rotate_range=0.3, scale_range=0.2,
        mode={"vol": "bilinear", "seg": "nearest"},
    )
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandAffined(
        keys=["vol", "seg"], prob=1.0,
        rotate_range=0.3, scale_range=0.2,
        mode=("bilinear", "nearest"),
        padding_mode="zeros",
    )
    monai_mb = measure_monai(monai_t, batch, ["vol", "seg"])

    del vol, seg, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_3d_elastic(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    seg = torch.randint(0, 5, (B, C, S, S, S), device="cuda").to(dtype)
    batch = {"vol": vol, "seg": seg}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=2)

    ba_t = batchaug.Rand3DElasticd(
        keys=["vol", "seg"], prob=1.0,
        sigma_range=(3.0, 5.0), magnitude_range=(0.1, 0.5),
        mode={"vol": "bilinear", "seg": "nearest"},
    )
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.Rand3DElasticd(
        keys=["vol", "seg"],
        sigma_range=(3.0, 5.0), magnitude_range=(0.1, 0.5),
        prob=1.0,
        mode=("bilinear", "nearest"),
        padding_mode="zeros",
    )
    monai_mb = measure_monai(monai_t, batch, ["vol", "seg"])

    del vol, seg, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_divisible_pad(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    seg = torch.randint(0, 5, (B, C, S, S, S), device="cuda").to(dtype)
    batch = {"vol": vol, "seg": seg}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=2)

    ba_t = batchaug.DivisiblePadd(keys=["vol", "seg"], k=48)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.DivisiblePadd(keys=["vol", "seg"], k=48)
    monai_mb = measure_monai(monai_t, batch, ["vol", "seg"])

    del vol, seg, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_scale_intensity(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandScaleIntensityd(keys=["vol"], prob=1.0, factors=0.5)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandScaleIntensityd(keys=["vol"], prob=1.0, factors=0.5)
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_shift_intensity(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandShiftIntensityd(keys=["vol"], prob=1.0, offsets=0.3)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandShiftIntensityd(keys=["vol"], prob=1.0, offsets=0.3)
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_std_shift_intensity(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandStdShiftIntensityd(keys=["vol"], prob=1.0, factors=3.0)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandStdShiftIntensityd(keys=["vol"], prob=1.0, factors=3.0)
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_scale_intensity_fixed_mean(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandScaleIntensityFixedMeand(keys=["vol"], prob=1.0, factors=0.5)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandScaleIntensityFixedMeand(keys=["vol"], prob=1.0, factors=0.5)
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_rician_noise(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandRicianNoised(keys=["vol"], prob=1.0, std=0.1)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandRicianNoised(keys=["vol"], prob=1.0, std=0.1)
    monai_mb = measure_monai(monai_t, batch, ["vol"])

    del vol, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_flip(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    seg = torch.randint(0, 5, (B, C, S, S, S), device="cuda").to(dtype)
    batch = {"vol": vol, "seg": seg}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=2)

    ba_t = batchaug.RandFlipd(keys=["vol", "seg"], prob=1.0)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandFlipd(keys=["vol", "seg"], prob=1.0, spatial_axis=None)
    monai_mb = measure_monai(monai_t, batch, ["vol", "seg"])

    del vol, seg, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_rotate(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    seg = torch.randint(0, 5, (B, C, S, S, S), device="cuda").to(dtype)
    batch = {"vol": vol, "seg": seg}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=2)

    ba_t = batchaug.RandRotated(
        keys=["vol", "seg"], prob=1.0, range_x=0.3,
        mode={"vol": "bilinear", "seg": "nearest"},
    )
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandRotated(
        keys=["vol", "seg"], prob=1.0, range_x=0.3,
        mode=("bilinear", "nearest"), padding_mode="border",
    )
    monai_mb = measure_monai(monai_t, batch, ["vol", "seg"])

    del vol, seg, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_zoom(B, C, S, dtype):
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    seg = torch.randint(0, 5, (B, C, S, S, S), device="cuda").to(dtype)
    batch = {"vol": vol, "seg": seg}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=2)

    ba_t = batchaug.RandZoomd(
        keys=["vol", "seg"], prob=1.0, min_zoom=0.8, max_zoom=1.2,
        mode={"vol": "bilinear", "seg": "nearest"},
    )
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    monai_t = monai.transforms.RandZoomd(
        keys=["vol", "seg"], prob=1.0, min_zoom=0.8, max_zoom=1.2,
        mode=("bilinear", "nearest"), keep_size=True, padding_mode="edge",
    )
    monai_mb = measure_monai(monai_t, batch, ["vol", "seg"])

    del vol, seg, batch
    torch.cuda.empty_cache()
    return monai_mb, ba_mb, in_mb


def bench_one_rand_conv(B, C, S, dtype):
    """BatchAug only: MONAI has no random convolution transform."""
    vol = torch.rand(B, C, S, S, S, device="cuda", dtype=dtype)
    batch = {"vol": vol}
    in_mb = input_size_mb(B, C, S, dtype, n_tensors=1)

    ba_t = batchaug.RandConvd(keys=["vol"], prob=1.0)
    ba_t(batch)
    ba_mb = measure_peak_mb(lambda: ba_t(batch))

    del vol, batch
    torch.cuda.empty_cache()
    return "-", ba_mb, in_mb


# ---------------------------------------------------------------------------
# TorchIO counterparts, with the same parameter ranges as the runners above.
# Differences between the matched algorithms are described in
# docs/torchio_comparison.md.
# ---------------------------------------------------------------------------

ROTATE_DEG = math.degrees(0.3)

# name in BENCHMARKS -> TorchIO transform
TORCHIO_TRANSFORMS = {
    "ScaleIntensityd (per element, all channels) [vol]":
        tio.Normalize(out_min=0.0, out_max=1.0, copy=False),
    "RandGaussianNoised [vol]": tio.Noise(std=(0.0, 0.5), copy=False),
    "RandAdjustContrastd [vol]":
        tio.Gamma(log_gamma=(math.log(0.5), math.log(4.5)), copy=False),
    "RandGaussianSmoothd [vol]": tio.Blur(std=(0.25, 1.5), copy=False),
    "RandSimulateLowResolutiond [vol]": tio.Anisotropy(downsampling=(1.0, 2.0), copy=False),
    "RandBiasFieldd [vol]": tio.BiasField(std=(0.0, 0.1), copy=False),
    "RandAffined [vol+seg]":
        tio.Affine(degrees=(-ROTATE_DEG, ROTATE_DEG), scales=(0.8, 1.2), copy=False),
    "Rand3DElasticd [vol+seg]":
        tio.ElasticDeformation(max_displacement=7.5, locked_borders=0, copy=False),
    "DivisiblePadd [vol+seg]": tio.EnsureShapeMultiple(48, copy=False),
    "RandRicianNoised [vol]": tio.Noise(std=(0.0, 0.1), rician=True, copy=False),
    "RandFlipd [vol+seg]": tio.Flip(axes=(0, 1, 2), copy=False),
    "RandRotated [vol+seg]":
        tio.Affine(degrees=(-ROTATE_DEG, ROTATE_DEG, 0, 0, 0, 0), copy=False),
    "RandZoomd [vol+seg]": tio.Affine(scales=(0.8, 1.2), isotropic=True, copy=False),
}


def bench_torchio(name, B, C, S):
    """Return TorchIO's peak MB for the counterpart of `name`."""
    transform = TORCHIO_TRANSFORMS[name]
    batch = {"vol": torch.rand(B, C, S, S, S, device="cuda")}
    if "seg" in name:
        batch["seg"] = torch.randint(0, 5, (B, C, S, S, S), device="cuda").float()
    transform(make_tio_batch(batch))
    peak_mb = measure_peak_mb(lambda: transform(make_tio_batch(batch)))
    del batch
    torch.cuda.empty_cache()
    return peak_mb


# ---------------------------------------------------------------------------
# Table printing
# ---------------------------------------------------------------------------

BENCHMARKS = {
    "ScaleIntensityd (per element×channel) [vol]": bench_one_scale_intensity_cw,
    "ScaleIntensityd (per element, all channels) [vol]": bench_one_scale_intensity_global,
    "RandAxisFlipd [vol+seg]": bench_one_rand_axis_flip,
    "RandRotate90d [vol+seg]": bench_one_rand_rotate90,
    "RandGaussianNoised [vol]": bench_one_rand_gaussian_noise,
    "RandAdjustContrastd [vol]": bench_one_rand_adjust_contrast,
    "RandGaussianSmoothd [vol]": bench_one_rand_gaussian_smooth,
    "RandGaussianSharpend [vol]": bench_one_rand_gaussian_sharpen,
    "RandSimulateLowResolutiond [vol]": bench_one_rand_simulate_low_resolution,
    "RandBiasFieldd [vol]": bench_one_rand_bias_field,
    "RandGibbsNoised [vol]": bench_one_rand_gibbs_noise,
    "RandAffined [vol+seg]": bench_one_rand_affine,
    "Rand3DElasticd [vol+seg]": bench_one_rand_3d_elastic,
    "DivisiblePadd [vol+seg]": bench_one_divisible_pad,
    "RandScaleIntensityd [vol]": bench_one_rand_scale_intensity,
    "RandShiftIntensityd [vol]": bench_one_rand_shift_intensity,
    "RandStdShiftIntensityd [vol]": bench_one_rand_std_shift_intensity,
    "RandScaleIntensityFixedMeand [vol]": bench_one_rand_scale_intensity_fixed_mean,
    "RandRicianNoised [vol]": bench_one_rand_rician_noise,
    "RandFlipd [vol+seg]": bench_one_rand_flip,
    "RandRotated [vol+seg]": bench_one_rand_rotate,
    "RandZoomd [vol+seg]": bench_one_rand_zoom,
    "RandConvd [vol]": bench_one_rand_conv,
}


def fmt_ratio(mb, in_mb):
    """Format overhead as ratio of input size."""
    if in_mb <= 0:
        return "    n/a"
    return f"{mb / in_mb:5.1f}x"


def fmt_cell(monai_mb, ba_mb, tio_mb, in_mb):
    """Format one (monai, batchaug, torchio, ratios) cell with fixed width.

    monai_mb and tio_mb are strings when there is no measurement ("-" or "OOM").
    """
    peaks = (monai_mb, ba_mb, tio_mb)
    values = [mb if isinstance(mb, str) else f"{mb:.1f}" for mb in peaks]
    ratios = ["" if isinstance(mb, str) else fmt_ratio(mb, in_mb) for mb in peaks]
    return " ".join([f"{v:>8}" for v in values] + [f"{r:>7}" for r in ratios])


# 3 values (8) + 3 ratios (7) + 5 spaces = 50
COL_W = 50
OOM_CELL = f"{'OOM':>8} {'OOM':>8} {'OOM':>8}".ljust(COL_W)
GAP = "   "


def run_sweep(name, bench_fn, B, spatial_sizes, channels_list, dtype):
    """Run one transform across all (spatial_size, channels) combos."""
    total_w = 7 + len(channels_list) * (COL_W + len(GAP))
    print(f"\n{'=' * total_w}")
    print(f"  {name}   (B={B})")
    print(f"{'=' * total_w}")

    # Header: channel labels centered over each group
    header = " " * 7
    for C in channels_list:
        label = f"C={C}"
        header += GAP + label.center(COL_W)
    print(header)

    # Sub-header
    sub = " " * 7
    for _ in channels_list:
        sub += GAP + f"{'monai':>8} {'batchaug':>8} {'torchio':>8} {'m/in':>7} {'b/in':>7} {'t/in':>7}"
    print(sub)

    # Units
    units = " " * 7
    for _ in channels_list:
        units += GAP + f"{'(MB)':>8} {'(MB)':>8} {'(MB)':>8}".ljust(COL_W)
    print(units)

    # Separator
    sep = "  " + "─" * 5
    for _ in channels_list:
        sep += GAP + "─" * COL_W
    print(sep)

    for S in spatial_sizes:
        row = f"  {S:>4}³"
        for C in channels_list:
            if not try_allocate(B, C, S):
                row += GAP + OOM_CELL
                continue
            try:
                monai_mb, ba_mb, in_mb = bench_fn(B, C, S, dtype)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                row += GAP + OOM_CELL
                continue
            tio_mb = "-"
            if name in TORCHIO_TRANSFORMS and dtype == torch.float32:
                try:
                    tio_mb = bench_torchio(name, B, C, S)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    tio_mb = "OOM"
            row += GAP + fmt_cell(monai_mb, ba_mb, tio_mb, in_mb)
        print(row)
        sys.stdout.flush()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark peak GPU memory: batchaug vs MONAI vs TorchIO"
    )
    parser.add_argument(
        "--batch_size", type=int, default=5,
        help="Batch size (default: 5)",
    )
    parser.add_argument(
        "--spatial_sizes", type=int, nargs="+", default=[64, 128, 256],
        help="Spatial sizes to sweep",
    )
    parser.add_argument(
        "--channels", type=int, nargs="+", default=[1, 4, 8],
        help="Channel counts to sweep",
    )
    parser.add_argument(
        "--transforms", type=str, nargs="+",
        default=list(BENCHMARKS.keys()),
        choices=list(BENCHMARKS.keys()),
        help="Which transforms to benchmark",
    )
    parser.add_argument(
        "--dtype", choices=["float32", "bfloat16"], default="float32",
        help="Input dtype. MONAI and TorchIO are only measured for float32",
    )
    args = parser.parse_args()

    device_name = torch.cuda.get_device_name(0)
    free_gb, total_gb = torch.cuda.mem_get_info()
    print(f"GPU: {device_name} ({total_gb / 1e9:.0f} GB, {free_gb / 1e9:.1f} GB free)")
    print(f"B={args.batch_size}, spatial={args.spatial_sizes}, C={args.channels}, dtype={args.dtype}")
    print(f"torch {torch.__version__}, torchio {tio.__version__}, batchaug backend {batchaug.get_backend()}")
    print(f"Peak memory above baseline (MB), median of {REPEATS} calls | m/in = monai/input, b/in = batchaug/input, "
          "t/in = torchio/input")

    for name in args.transforms:
        bench_fn = BENCHMARKS[name]
        run_sweep(name, bench_fn, args.batch_size, args.spatial_sizes,
                  args.channels, getattr(torch, args.dtype))

    print()


if __name__ == "__main__":
    main()
