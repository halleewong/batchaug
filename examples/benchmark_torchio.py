"""Benchmark batchaug vs TorchIO v2 batched (per-instance) augmentation on GPU.

TorchIO v2 (pre-release, `pip install --pre torchio`) accepts a SubjectsBatch
of shape (B, C, I, J, K) on the GPU and samples parameters per batch element.
This script times matched transform pairs on the same tensors, then times a
small pipeline, then checks per-element behavior of both libraries.

TorchIO transforms set per_instance=True (the default in 2.0.0a2) so that
parameters are sampled separately for each batch element, as in batchaug.

TorchIO transforms run with copy=False on a fresh SubjectsBatch wrapper per
call, so neither library pays for a deep copy of the input. One extra row
times TorchIO's default (copy=True) Compose.

Usage:
    python examples/benchmark_torchio.py 2>&1 | tee examples/benchmark_torchio.log
    python examples/benchmark_torchio.py --configs 5,4,128 16,1,128
"""

import argparse
import math
import warnings

import torch
import torchio as tio

import batchaug

warnings.filterwarnings("ignore", module="torchio")


def cuda_timer(fn, warmup=3, repeats=10):
    """Time a function using CUDA events. Returns median ms."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def make_tio_batch(batch):
    """Wrap batchaug-style {"vol", "seg"} tensors as a TorchIO SubjectsBatch (no copy)."""
    B = batch["vol"].shape[0]
    images = {
        "vol": tio.ImagesBatch(batch["vol"], [tio.AffineMatrix() for _ in range(B)],
                               image_class=tio.ScalarImage),
    }
    if "seg" in batch:
        images["seg"] = tio.ImagesBatch(batch["seg"], [tio.AffineMatrix() for _ in range(B)],
                                        image_class=tio.LabelMap)
    return tio.SubjectsBatch(images)


# ---------------------------------------------------------------------------
# Matched pairs: (name, needs_seg, batchaug transform, torchio transform, note)
# Ranges follow examples/benchmark_time.py. In TorchIO v2 a scalar parameter is
# a fixed value, so random ranges are passed as (lo, hi) tuples. Every transform is applied to every
# element (prob=1 / p=1) except flip, which uses p=0.5 in both so that the
# per-element selection is exercised.
# ---------------------------------------------------------------------------

ELASTIC_CONTROL_POINTS = 7  # TorchIO default


def elastic_settings(S):
    """Elastic parameters that give both libraries similar displacement fields.

    TorchIO draws U(-d, d) at control points and upsamples them trilinearly;
    batchaug (like MONAI) draws U(-1, 1) per voxel, smooths with a Gaussian and
    multiplies by a magnitude. For control-point spacing h, the trilinear kernel
    has standard deviation h / sqrt(6), which is used as the Gaussian sigma.
    The magnitude then equates the RMS displacement of the two fields.
    TorchIO's default d of 7.5 voxels is scaled with S so that the deformation
    relative to the volume is the same for every size.

    Returns (max_displacement, sigma, magnitude), in voxels.
    """
    max_displacement = 7.5 * S / 128
    sigma = (S - 1) / (ELASTIC_CONTROL_POINTS - 1) / math.sqrt(6)
    tio_gain = (2 / 3) ** 1.5
    gaussian_gain = (1 / (2 * math.sqrt(math.pi) * sigma)) ** 1.5
    return max_displacement, sigma, max_displacement * tio_gain / gaussian_gain


def elastic_pair(S, keys, modes):
    d, sigma, magnitude = elastic_settings(S)
    # locked_borders=0: batchaug also displaces voxels near the border.
    return (
        batchaug.Rand3DElasticd(keys=keys, prob=1.0, sigma_range=(sigma, sigma),
                                magnitude_range=(magnitude, magnitude), mode=modes),
        tio.ElasticDeformation(num_control_points=ELASTIC_CONTROL_POINTS, max_displacement=d,
                               locked_borders=0, copy=False, per_instance=True),
    )


def matched_pairs(S):
    vs = ["vol", "seg"]
    modes = {"vol": "bilinear", "seg": "nearest"}
    return [
        ("Flip (axis 0, p=0.5)", True,
         batchaug.RandFlipd(keys=vs, prob=0.5, spatial_axis=0),
         tio.Flip(axes=0, p=0.5, copy=False, per_instance=True),
         ""),
        ("Affine (rot+scale)", True,
         batchaug.RandAffined(keys=vs, prob=1.0, rotate_range=0.3, scale_range=0.2, mode=modes),
         tio.Affine(degrees=(-math.degrees(0.3), math.degrees(0.3)), scales=(0.8, 1.2), copy=False, per_instance=True),
         ""),
        ("Elastic", True,
         *elastic_pair(S, vs, modes),
         "matched RMS displacement and smoothness; smoothed dense field vs control points"),
        ("Gaussian noise", False,
         batchaug.RandGaussianNoised(keys=["vol"], prob=1.0, mean=0.0, std=0.5),
         tio.Noise(std=(0.0, 0.5), copy=False, per_instance=True),
         ""),
        ("Rician noise", False,
         batchaug.RandRicianNoised(keys=["vol"], prob=1.0, std=0.1),
         tio.Noise(std=(0.0, 0.1), rician=True, copy=False, per_instance=True),
         ""),
        ("Gamma", False,
         batchaug.RandAdjustContrastd(keys=["vol"], prob=1.0, gamma=(0.5, 4.5)),
         tio.Gamma(log_gamma=(math.log(0.5), math.log(4.5)), copy=False, per_instance=True),
         "batchaug rescales to [0,1] first (MONAI); torchio applies sign(x)|x|^g"),
        ("Gaussian blur", False,
         batchaug.RandGaussianSmoothd(keys=["vol"], prob=1.0, sigma_x=(0.25, 1.5),
                                      sigma_y=(0.25, 1.5), sigma_z=(0.25, 1.5)),
         tio.Blur(std=(0.25, 1.5), copy=False, per_instance=True),
         ""),
        ("Bias field", False,
         batchaug.RandBiasFieldd(keys=["vol"], prob=1.0, degree=3, coeff_range=(0.0, 0.1)),
         tio.BiasField(std=(0.0, 0.1), copy=False, per_instance=True),
         "different algorithms: Legendre polynomial vs upsampled coarse noise"),
        ("Low resolution", False,
         batchaug.RandSimulateLowResolutiond(keys=["vol"], prob=1.0, zoom_range=(0.5, 1.0)),
         tio.Anisotropy(downsampling=(1.0, 2.0), copy=False, per_instance=True),
         "batchaug degrades all 3 axes; torchio degrades 1 random axis"),
        ("Rescale to [0,1]", False,
         batchaug.ScaleIntensityd(keys=["vol"], channel_wise=False),
         tio.Normalize(out_min=0.0, out_max=1.0, copy=False, per_instance=True),
         "torchio takes min/max from element 0 only (see checks)"),
    ]


def pipelines():
    """Return [(name, batchaug transforms, torchio transforms)]."""
    vs = ["vol", "seg"]
    modes = {"vol": "bilinear", "seg": "nearest"}
    ba_spatial = [
        batchaug.RandFlipd(keys=vs, prob=0.5, spatial_axis=0),
        batchaug.RandAffined(keys=vs, prob=1.0, rotate_range=math.radians(15), mode=modes),
    ]
    tio_spatial = [tio.Flip(axes=0, p=0.5, per_instance=True),
                   tio.Affine(degrees=(-15, 15), per_instance=True)]
    return [
        ("flip -> affine -> rescale -> noise",
         ba_spatial + [
             batchaug.ScaleIntensityd(keys=["vol"]),
             batchaug.RandGaussianNoised(keys=["vol"], prob=1.0, std=0.1),
         ],
         tio_spatial + [
             tio.Normalize(out_min=0.0, out_max=1.0, per_instance=True),
             tio.Noise(std=(0.0, 0.1), per_instance=True),
         ]),
        ("flip -> affine -> gamma -> blur",
         ba_spatial + [
             batchaug.RandAdjustContrastd(keys=["vol"], prob=1.0, gamma=(0.5, 4.5)),
             batchaug.RandGaussianSmoothd(keys=["vol"], prob=1.0, sigma_x=(0.25, 1.5),
                                          sigma_y=(0.25, 1.5), sigma_z=(0.25, 1.5)),
         ],
         tio_spatial + [
             tio.Gamma(log_gamma=(math.log(0.5), math.log(4.5)), per_instance=True),
             tio.Blur(std=(0.25, 1.5), per_instance=True),
         ]),
    ]


def make_batch(B, C, S, seg=True):
    batch = {"vol": torch.rand(B, C, S, S, S, device="cuda")}
    if seg:
        batch["seg"] = torch.randint(0, 5, (B, C, S, S, S), device="cuda").float()
    return batch


def bench(configs, repeats):
    for B, C, S in configs:
        print(f"\n=== B={B} C={C} S={S}^3 ===")
        print(f"{'Transform':24s} {'batchaug (ms)':>14s} {'torchio (ms)':>13s} {'ratio':>7s}  note")
        for name, needs_seg, ba_t, tio_t, note in matched_pairs(S):
            batch = make_batch(B, C, S, seg=needs_seg)
            ba_ms = cuda_timer(lambda: ba_t(batch), repeats=repeats)
            tio_ms = cuda_timer(lambda: tio_t(make_tio_batch(batch)), repeats=repeats)
            print(f"{name:24s} {ba_ms:14.2f} {tio_ms:13.2f} {tio_ms / ba_ms:6.1f}x  {note}")
            del batch
            torch.cuda.empty_cache()

        batch = make_batch(B, C, S)
        for name, ba_ts, tio_ts in pipelines():
            variants = [
                ("batchaug Compose eager", batchaug.Compose(ba_ts, lazy=False), lambda: batch),
                ("batchaug Compose lazy", batchaug.Compose(ba_ts, lazy=True), lambda: batch),
                ("torchio Compose copy=False", tio.Compose(tio_ts, copy=False),
                 lambda: make_tio_batch(batch)),
                ("torchio Compose copy=True", tio.Compose(tio_ts, copy=True),
                 lambda: make_tio_batch(batch)),
            ]
            print(f"Pipeline {name}:")
            for label, transform, make_input in variants:
                ms = cuda_timer(lambda: transform(make_input()), repeats=repeats)
                print(f"  {label:28s} {ms:8.2f} ms")
        del batch
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Behavior checks
# ---------------------------------------------------------------------------

def check_per_element():
    """Identical elements in, check outputs differ across the batch."""
    print("\n=== Per-element sampling (B=4 identical inputs; max |out_i - out_0|) ===")
    torch.manual_seed(0)
    S = 48
    one = torch.rand(1, 1, S, S, S, device="cuda")
    batch = {"vol": one.repeat(4, 1, 1, 1, 1),
             "seg": (one.repeat(4, 1, 1, 1, 1) > 0.5).float()}
    for name, needs_seg, ba_t, tio_t, _ in matched_pairs(S):
        if name.startswith("Rescale"):
            continue
        b = {k: v.clone() for k, v in batch.items() if needs_seg or k == "vol"}
        ba_out = ba_t(b)["vol"]
        tio_out = tio_t(make_tio_batch({k: v.clone() for k, v in b.items()})).vol.data
        ba_d = [f"{(ba_out[i] - ba_out[0]).abs().max().item():.3f}" for i in range(1, 4)]
        tio_d = [f"{(tio_out[i] - tio_out[0]).abs().max().item():.3f}" for i in range(1, 4)]
        print(f"{name:24s} batchaug {ba_d}  torchio {tio_d}")


def check_elastic_match(S, B=8):
    """Measure the displacement each elastic transform applies.

    Transforms a coordinate image (channel i holds the voxel index along axis
    i), so output minus input is the displacement. A border margin is excluded
    because samples from outside the volume are not coordinates.
    """
    torch.manual_seed(0)
    axis = torch.arange(S, device="cuda", dtype=torch.float32)
    coords = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"))
    batch = {"vol": coords.expand(B, -1, -1, -1, -1).clone()}
    d, sigma, magnitude = elastic_settings(S)
    ba_t, tio_t = elastic_pair(S, ["vol"], {"vol": "bilinear"})
    ba_out = ba_t(batch)["vol"]
    tio_out = tio_t(make_tio_batch({"vol": batch["vol"].clone()})).vol.data
    m = S // 4
    inner = (..., slice(m, -m), slice(m, -m), slice(m, -m))
    print(f"\n=== Elastic displacement at S={S} (voxels) ===")
    print(f"torchio max_displacement={d:.2f}; batchaug sigma={sigma:.2f} magnitude={magnitude:.1f}")
    for name, out in (("batchaug", ba_out), ("torchio", tio_out)):
        disp = (out - batch["vol"])[inner]
        rms = disp.square().mean().sqrt()
        grad = disp.diff(dim=-1).square().mean().sqrt()
        print(f"{name:9s} RMS displacement {rms:.2f}, RMS change between neighbouring voxels {grad:.3f}")


def check_intensity_stats():
    """Elements with different intensity ranges: is each normalized on its own?"""
    print("\n=== Rescale / standardize on elements with different ranges ===")
    torch.manual_seed(0)
    scales = torch.tensor([1.0, 10.0, 100.0, 1000.0], device="cuda").view(4, 1, 1, 1, 1)
    vol = torch.rand(4, 1, 32, 32, 32, device="cuda") * scales
    ba_out = batchaug.ScaleIntensityd(keys=["vol"])({"vol": vol.clone()})["vol"]
    tio_norm = tio.Normalize(out_min=0.0, out_max=1.0, per_instance=True)(make_tio_batch({"vol": vol.clone()})).vol.data
    tio_std = tio.Standardize(per_instance=True)(make_tio_batch({"vol": vol.clone()})).vol.data
    for i in range(4):
        print(f"elem {i} (scale {scales[i].item():6.0f}): "
              f"batchaug ScaleIntensity [{ba_out[i].min():.2f}, {ba_out[i].max():.2f}] "
              f"mean={ba_out[i].mean():.2f}   "
              f"torchio Normalize [{tio_norm[i].min():.2f}, {tio_norm[i].max():.2f}] "
              f"mean={tio_norm[i].mean():.2f}   "
              f"torchio Standardize mean={tio_std[i].mean():.2f} std={tio_std[i].std():.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=["5,4,128", "16,1,128", "32,1,64", "2,1,256"],
                        help="B,C,S triples")
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    configs = [tuple(int(x) for x in c.split(",")) for c in args.configs]

    print(f"torch {torch.__version__}, torchio {tio.__version__}, "
          f"batchaug backend {batchaug.get_backend()}, GPU {torch.cuda.get_device_name()}")
    check_per_element()
    check_intensity_stats()
    for S in sorted({S for _, _, S in configs}):
        check_elastic_match(S)
    bench(configs, args.repeats)


if __name__ == "__main__":
    main()
