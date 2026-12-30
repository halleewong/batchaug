# Parameter Sampling Across Batch and Channel Dimensions

Every `BatchTransform` samples parameters once per batch in `sample_params()`, then applies them identically to all dict keys via `BatchDictTransform`. This document describes what is sampled and at what granularity.

## Summary Table

| Transform | User Parameters | Sampled Per Batch Element |
|-----------|----------------|--------------------------|
| **RandAxisFlip** | — | axis (from {0,1,2}) |
| **RandFlip** | `spatial_axis` | — |
| **RandRotate90** | `max_k`, `spatial_axes` | k (from {1,...,max_k}) |
| **RandRotate** | `range_x/y/z` | angles `(3,)` |
| **RandAffine** | `rotate_range`, `shear_range`, `translate_range`, `scale_range` | angles `(3,)`, shear `(6,)`, shift `(3,)`, scale `(3,)` |
| **RandZoom** | `min_zoom`, `max_zoom` | zoom factor |
| **Rand3DElastic** | `sigma_range`, `magnitude_range` | sigma, magnitude, displacement `(3,H,W,D)` |
| **RandSimulateLowResolution** | `zoom_range` | zoom factor |
| **RandConv** | `kernel_sizes`, `mixing`, `distribution`, `rand_bias` | weights `(1,ks,ks,ks)`, bias, mixing alpha |
| **RandGaussianNoise** | `mean`, `std` | mean, std, noise `(C,H,W,D)` |
| **RandRicianNoise** | `mean`, `std`, `sample_std` | std, two noise tensors `(C,H,W,D)` (generated from a sampled seed with the Triton backend) |
| **RandBiasField** | `degree`, `coeff_range` | coefficients `(n_coeff,)` |
| **RandGibbsNoise** | `alpha` | alpha |
| **RandAdjustContrast** | `gamma` | gamma |
| **RandScaleIntensity**, **RandStdShiftIntensity**, **RandScaleIntensityFixedMean** | `factors` | factor |
| **RandShiftIntensity** | `offsets` | offset |
| **RandGaussianSmooth** | `sigma_x/y/z` | sigma_x, sigma_y, sigma_z |
| **RandGaussianSharpen** | `sigma1_x/y/z`, `sigma2_x/y/z`, `alpha` | sigma1_x/y/z, sigma2_x/y/z, alpha |

Every transform in the table also samples whether to apply itself to each element, with probability `prob`. `ScaleIntensity` and `DivisiblePad` are deterministic.

The only sampled value shared by the whole batch is the kernel size of `RandConv`.

## Detailed Notes

### Channel-wise behavior

No random transform samples different *parameter values* per channel. All channels within a batch element receive the same augmentation parameters. `ScaleIntensity`, `RandStdShiftIntensity` and `RandScaleIntensityFixedMean` have a `channel_wise` option, which computes intensity statistics (min/max, std or mean) per channel. These come from the data and are not sampled.

However, some transforms produce different *values* per channel despite sharing parameters:

- **RandGaussianNoise** and **RandRicianNoise**: mean and std are shared across channels, but the noise is drawn independently for each channel and voxel.
- **All geometric transforms** (flip, rotate90, rotate, affine, zoom, elastic): the transformation is identical for all channels — every channel is warped/flipped in exactly the same way.

### Dict key sharing

For `BatchDictTransform` wrappers (the `d`-suffixed classes), `sample_params()` is called **once** and the same parameters are applied to every key. This ensures paired data (e.g. vol + seg) receives identical geometric transforms and identical noise/bias patterns.

`RandAffined`, `RandRotated`, `RandZoomd` and `Rand3DElasticd` allow **per-key interpolation modes** — e.g. `mode={"vol": "bilinear", "seg": "nearest"}` — while still sharing the same spatial transformation.

### Pre-generated tensors

Several transforms pre-generate large tensors in `sample_params()` so they are shared across dict keys:

| Transform | What's pre-generated | Why |
|-----------|---------------------|-----|
| RandGaussianNoise | noise tensor `(B,C,H,W,D)` | Same noise added to all keys |
| RandRicianNoise | two unit noise tensors `(B,C,H,W,D)`, or a seed for the Triton kernel | Same noise added to all keys |
| RandConv | weights `(B,1,ks,ks,ks)` | Same convolution applied to all keys |
| RandGaussianSmooth | 1D kernels per axis `(B,K)` | Same blur applied to all keys |
| RandGaussianSharpen | two sets of 1D kernels + alpha | Same sharpening for all keys |
| RandBiasField | coefficients, plus the Legendre basis `(n_coeff,H,W,D)` with the PyTorch backend (the Triton kernel computes it on the fly for `degree=3`) | Same bias field for all keys |
| RandGibbsNoise | k-space mask `(B,1,H,W,D)` | Same truncation for all keys |
| Rand3DElastic | deformed grid `(B,H,W,D,3)` | Same deformation for all keys |

### RandAffine range parameters

`rotate_range`, `shear_range`, `translate_range`, and `scale_range` all follow the same sampling convention via `_sample_range()`:

| Input type | Sampling behaviour |
|------------|-------------------|
| `scalar r` | Uniform from `[-r, +r]` |
| List of scalars, `(low, high)` tuples or `None` | One entry per axis (six for `shear_range`), each sampled independently: `r` from `[-r, +r]`, `(low, high)` from `[low, high]`. Axes with `None` or without an entry are not changed |

A plain scalar is therefore **not** a fixed value — it defines a symmetric range. For example, `translate_range=5` samples a translation in `[-5, 5]` voxels independently for each of the 3 spatial axes.

As in MONAI, a `(low, high)` range must be inside a list. `translate_range=(2, 3)` means `[-2, 2]` for the first axis, `[-3, 3]` for the second, and no change for the third. To sample every axis from `[2, 3]`, pass `[(2, 3)] * 3`. To fix a parameter at `v`, pass `[(v, v)] * 3`.

`RandRotate` has one argument per axis, so `range_x=(low, high)` samples from `[low, high]`.

Units: `rotate_range` is in radians, `shear_range` is dimensionless, `translate_range` is in voxels, `scale_range` is an offset added to 1.0 (so `scale_range=0.1` gives scale factors in `[0.9, 1.1]`).

### Probability mask

Every `BatchTransform` samples a boolean mask `(B,)` where each element is independently drawn from Bernoulli(`prob`). Elements where `mask=False` are left unchanged.

### DivisiblePad

`DivisiblePad` is **not** a `BatchTransform` — it is deterministic, has no probability mask, and applies uniformly to all elements. It only pads spatial dimensions up to the next multiple of `k`.
