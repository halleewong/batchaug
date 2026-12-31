# BatchAug

[![PyPI version](https://img.shields.io/pypi/v/batchaug.svg)](https://pypi.org/project/batchaug/) 
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/batchaug?period=total&units=INTERNATIONAL_SYSTEM&left_color=GREY&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/batchaug)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/halleewong/batchaug/blob/main/LICENSE)

Batched GPU augmentations for 3D medical imaging data. The API mirrors [MONAI](https://github.com/Project-MONAI/MONAI) but performs augmentations over an entire batch at once, sampling independent random parameters per batch element (similar to [Kornia](https://github.com/kornia/kornia) for 2D). Like MONAI, dictionary transforms apply the same augmentation to volumes and segmentations, keeping paired data aligned. The package provides both PyTorch and Triton backends and automatically selects a default for each transform based on benchmarks.

![BatchAug transforms applied to OASIS T1 brain MRI](https://raw.githubusercontent.com/halleewong/batchaug/main/examples/gifs_brain/combined_small.gif)

See [docs/gallery.md](https://github.com/halleewong/batchaug/blob/main/docs/gallery.md) for per-transform visualizations with the init code used to generate each one.

- **MONAI-compatible API** — same transform names and argument conventions as MONAI. Given the same parameters, most transforms match MONAI's output; some defaults differ ([details](https://github.com/halleewong/batchaug/blob/main/docs/defaults.md))
- **Independent augmentation across batch** (B dimension) — each batch element samples its own random parameters
- **Same augmentation across channels** (C dimension) — all paired volumes get the same transform
- **GPU-native** — all operations stay on CUDA, no CPU roundtrips
- **Fast** — over 1000x faster than MONAI per-sample loops for some transforms ([benchmarks](#benchmarks))
- **Auto backend selection** — Triton fused kernels where they are usually faster, PyTorch/cuDNN elsewhere
- **dtype support** — works with both `float32` and `bfloat16`

## Comparison with Other Libraries

| Library | 2D | 3D | Batched<sup>1</sup> | GPU | Triton |
|---------|----|----|---------|-----|--------|
| [torchvision](https://github.com/pytorch/vision) | ✅ | ❌ | ❌ | ○ | ❌ |
| [kornia](https://github.com/kornia/kornia) | ✅ | ○ | ✅ | ✅ | ❌ |
| [MONAI](https://github.com/Project-MONAI/MONAI) | ✅ | ✅ | ❌ | ○ | ❌ |
| [batchgenerators](https://github.com/MIC-DKFZ/batchgenerators) | ✅ | ✅ | ✅ | ❌ | ❌ |
| [TorchIO](https://github.com/TorchIO-project/torchio)<sup>2</sup> | ✅ | ✅ | ✅ | ✅ | ❌ |
| **batchaug** | ❌ | ✅ | ✅ | ✅ | ✅ |

○ = partial support

<sup>1</sup> accepts a batch of examples as input with shape `B C H W D` and samples augmentation parameters independently for each example

<sup>2</sup> batched and GPU support are in TorchIO v2 (pre-release); see [per-instance augmentation](https://docs.torchio.org/2.0/concepts/per-instance-augmentation/) and our [comparison to TorchIO](https://github.com/halleewong/batchaug/blob/main/docs/torchio_comparison.md)

## Installation

Requires PyTorch with CUDA. Install PyTorch first following [pytorch.org](https://pytorch.org/get-started/locally/), then install BatchAug:

```
pip install batchaug
```

Triton is installed automatically on Linux. On other platforms, BatchAug uses the PyTorch backend.

To install from source:

```
git clone https://github.com/halleewong/batchaug.git
cd batchaug
pip install -e .
```

To also install test dependencies and run the tests (requires a CUDA GPU):

```
pip install -e ".[test]"
python -m pytest tests/ -v
```

## Documentation

The [docs folder](https://github.com/halleewong/batchaug/tree/main/docs) has a reference for every transform, an image gallery, and pages on parameter sampling, default settings and data types. It also has a [comparison to TorchIO](https://github.com/halleewong/batchaug/blob/main/docs/torchio_comparison.md) and a [comparison of GPU memory use](https://github.com/halleewong/batchaug/blob/main/docs/memory.md) with MONAI and TorchIO. The [examples folder](https://github.com/halleewong/batchaug/tree/main/examples) has the benchmark scripts and a visualization notebook.

## Usage

All inputs have shape `(B, C, H, W, D)` where B is the batch size and C is the number of channels (e.g. query/support slices in a few-shot task). The same augmentation parameters are applied to all channels within a batch element, but different parameters are sampled for each batch element.

### Task Augmentation

Sometimes it is useful to apply the same augmentations across a set of volumes and segmentations from the same dataset — i.e., *task augmentations* as in [UniverSeg](https://arxiv.org/abs/2304.06131), [Tyche](https://arxiv.org/abs/2401.13650), [MultiverSeg](https://arxiv.org/abs/2412.15058), and [Segmento](https://arxiv.org/abs/2612.18696). In this setting, the channel dimension stores different examples from the same task. 

`BatchAug` samples parameters independently for each entry in the batch, then applies the same transformation to every entry along the channel dimension. Dictionary transforms apply the same augmentation to all keys, so paired data (e.g. vol + seg) stays aligned. For more details on parameter sampling, see [docs/sampling.md](https://github.com/halleewong/batchaug/blob/main/docs/sampling.md).

```python
import torch
import batchaug

# Paired volume and segmentation on GPU
batch = {
    "vol": torch.randn(5, 4, 128, 128, 128, device="cuda"),
    "seg": torch.randn(5, 4, 128, 128, 128, device="cuda"),
}

# Compose a pipeline
task_augs = batchaug.Compose(
    transforms=[
        batchaug.RandRotate90d(keys=["vol", "seg"], prob=0.5, max_k=3, spatial_axes=(0, 1)),
        batchaug.RandAxisFlipd(keys=["vol", "seg"], prob=0.5),
        batchaug.RandGaussianNoised(keys=["vol"], prob=0.5, mean=0.0, std=0.5),
        batchaug.RandAffined(keys=["vol", "seg"], prob=0.5,
                             rotate_range=0.785, shear_range=0.3, translate_range=5),
        batchaug.ScaleIntensityd(keys=["vol"]),
    ],
    lazy=True,
    mode={"vol": "bilinear", "seg": "nearest"},
)

augmented_batch = task_augs(batch)
```

With `lazy=True`, geometric transforms (rotations, flips, affines) are fused into a single `grid_sample` call, avoiding redundant interpolation. The fused call uses the `mode` and `padding_mode` passed to `Compose`, not those of the individual transforms. Intensity transforms are applied eagerly at their position in the pipeline.

This replaces the slow per-sample loop required by MONAI:

```python
# Before: MONAI per-sample loop (slow, sequential)
monai_aug = monai.transforms.Compose([...])  # same transforms, MONAI API

augmented = {"vol": [], "seg": []}
for i in range(B):
    sample = {"vol": batch["vol"][i], "seg": batch["seg"][i]}
    out = monai_aug(sample)
    augmented["vol"].append(out["vol"])
    augmented["seg"].append(out["seg"])
augmented = {k: torch.stack(v) for k, v in augmented.items()}
```

The same parameters are used for each channel within a batch element. To perform data augmentation independently across channels, simply reshape the data to merge the B and C dimensions (into the B dimension), apply the augmentation, then reshape back:

```python
# t is any transform, e.g. batchaug.RandGaussianNoise(prob=0.5)
# For independent channel augmentation, merge B and C dims
B, C = vol.shape[:2]
vol = vol.view(B * C, 1, *vol.shape[2:])  # (B*C, 1, H, W, D)
aug_vol = t(vol)
aug_vol = aug_vol.view(B, C, *aug_vol.shape[2:])
```

### Data Augmentation

Apply transforms directly to tensors (without dictionary wrapping) when you don't need paired augmentation across keys.

```python
import torch
import batchaug

vol = torch.randn(8, 1, 64, 64, 64, device="cuda")

# Individual transforms
t = batchaug.RandGaussianNoise(prob=0.5, mean=0.0, std=(0.1, 0.5))
noisy_vol = t(vol)

# Or use sample_params / apply for full control
params = t.sample_params(vol.shape[0], vol.shape, vol.device)
noisy_vol = t.apply(vol, params)
```

### Backends: PyTorch and Triton

BatchAug includes two backends: a pure **PyTorch** backend and a **Triton** backend with custom fused kernels. When Triton is installed, it is used by default for the transforms where it is usually faster, though not for every input size:

| Transform | Default backend | Why |
|-----------|----------------|-----|
| `ScaleIntensity` | Triton | Fused min/max reduction + rescale |
| `RandAdjustContrast` | Triton | Fused normalize + pow + denormalize |
| `RandBiasField` | Triton | On-the-fly Legendre polynomial eval avoids large basis tensor |
| `RandRicianNoise` | Triton | Noise generated inside the kernel |
| `RandScaleIntensity`, `RandShiftIntensity`, `RandStdShiftIntensity`, `RandScaleIntensityFixedMean` | Triton | Fused elementwise kernels |
| `RandGaussianSmooth` | PyTorch | cuDNN's conv3d is faster than custom Triton separable conv |
| `RandGaussianSharpen` | PyTorch | Uses smooth internally, same cuDNN advantage |
| `RandConv` | PyTorch | Grouped conv trick is already a single cuDNN call; Triton not expected to help |
| All others | PyTorch | Already use optimized CUDA ops (cuFFT, grid_sample, etc.) |

This happens transparently — `batchaug.ScaleIntensity` resolves to the Triton version, while `batchaug.RandGaussianSmooth` resolves to the PyTorch version. You can override:

```python
import batchaug

# Choose the backend for transforms created after this call
batchaug.set_backend("pytorch")  # always use PyTorch
batchaug.set_backend("triton")   # use Triton for every transform that has a Triton version, PyTorch for the rest
batchaug.set_backend("auto")     # use the backend that is usually faster for each transform (default)

# Or import from a specific backend directly
from batchaug.pytorch import ScaleIntensity   # PyTorch version
from batchaug.triton import ScaleIntensity    # Triton version
```

### Benchmarks

Per-transform speedup over MONAI's per-sample loop on GPU, using the default auto backend. Measured on December 29, 2026 with BatchAug v0.2.0 and MONAI 1.5.2 on an NVIDIA L40S with 16 dedicated CPU cores (B=5, C=4, 128³; median of 3 runs of `examples/benchmark_time.py`):

| Transform | MONAI (ms) | BatchAug (ms) | Speedup |
|-----------|-----------|--------------|---------|
| RandRicianNoise | 1967.9 | 0.6 | **3383x** |
| RandBiasField | 745.4 | 0.6 | **1262x** |
| RandStdShiftIntensity | 419.1 | 0.8 | **496x** |
| RandGaussianNoise | 980.4 | 2.6 | **372x** |
| Rand3DElastic | 171.9 | 9.8 | **18x** |
| RandAffine | 92.2 | 11.9 | **7.7x** |
| RandGibbsNoise | 42.8 | 12.4 | **3.5x** |
| ScaleIntensity | 2.4 | 0.8 | **3.1x** |
| DivisiblePad | 4.5 | 1.8 | **2.5x** |
| RandAdjustContrast | 1.7 | 0.8 | **2.1x** |
| RandScaleIntensityFixedMean | 1.5 | 0.8 | **1.9x** |
| RandScaleIntensity | 1.1 | 0.6 | **1.8x** |
| RandShiftIntensity | 1.1 | 0.6 | **1.8x** |
| RandRotate | 18.0 | 11.8 | **1.5x** |
| RandGaussianSmooth | 5.5 | 3.6 | **1.5x** |
| RandGaussianSharpen | 10.3 | 7.5 | **1.4x** |
| RandRotate90 | 3.9 | 4.1 | 1.0x |
| RandZoom | 11.0 | 11.1 | 1.0x |
| RandAxisFlip | 3.4 | 4.0 | 0.9x |
| RandFlip | 3.4 | 4.3 | 0.8x |
| RandSimulateLowResolution | 1.3 | 2.1 | 0.6x |

MONAI timings for CPU-bound transforms (e.g. noise and bias field) depend on the CPU and its load, so these speedups will vary between machines. `RandGaussianSmooth`, `RandGaussianSharpen` and `RandSimulateLowResolution` were run with [MONAI-matching settings](#recommended-defaults-vs-monai-parity).

Compared with TorchIO v2 (2.0.0a2, pre-release), BatchAug has similar speed for flip, affine and Gaussian blur at 128³ and 256³, and is faster for noise, gamma and intensity rescaling. TorchIO is faster for elastic on small batches of large volumes (B=2, 256³). See [docs/torchio_comparison.md](https://github.com/halleewong/batchaug/blob/main/docs/torchio_comparison.md) for timings and differences in behavior.

The Triton backend provides additional speedups over the PyTorch backend for these transforms:

| Transform | Triton vs PyTorch | Why |
|-----------|------------------|-----|
| RandBiasField | 4.1–18.7x | On-the-fly Legendre eval avoids large basis tensor |
| RandRicianNoise | 5.0–12.9x | Fused noise generation + magnitude |
| RandAdjustContrast | 2.5–5.7x | Fused normalize + pow + denormalize |
| ScaleIntensity | 3.3–4.8x | Fused min/max reduction + rescale |
| RandScaleIntensityFixedMean | 1.3–3.4x | Fused mean reduction + rescale |
| RandScaleIntensity | 1.5–2.5x | Fused elementwise kernel |
| RandShiftIntensity | 1.4–2.4x | Fused elementwise kernel |
| RandStdShiftIntensity | 0.7–2.0x | Fused std reduction + shift |

Measured on an NVIDIA L40S at 128³ and 256³ with B=4–8 and C=1–4. Timings include parameter sampling. Ranges cover all sizes over 3 runs of `examples/benchmark_triton.py`.

### Available Transforms

See [docs/gallery.md](https://github.com/halleewong/batchaug/blob/main/docs/gallery.md) for visualizations of each random transform on example data (brain MRI).

**Composition**

| Transform | Description |
|-----------|-------------|
| `Compose` | Sequential pipeline with optional lazy geometric fusion |

**Geometric**

| Transform | Dict version | Description |
|-----------|-------------|-------------|
| `Rand3DElastic` | `Rand3DElasticd` | Random elastic deformation via smoothed displacement fields |
| `RandAffine` | `RandAffined` | Random affine (rotate, shear, translate, scale) with per-key interpolation modes |
| `RandAxisFlip` | `RandAxisFlipd` | Random flip along a spatial axis |
| `RandFlip` | `RandFlipd` | Flip along specified axes |
| `RandRotate` | `RandRotated` | Arbitrary-angle rotation |
| `RandRotate90` | `RandRotate90d` | Random 90-degree rotation |
| `RandZoom` | `RandZoomd` | Random zoom/scale |

**Intensity**

| Transform | Dict version | Description |
|-----------|-------------|-------------|
| `RandAdjustContrast` | `RandAdjustContrastd` | Gamma correction |
| `RandBiasField` | `RandBiasFieldd` | Polynomial bias field |
| `RandConv` | `RandConvd` | Random convolution (texture/colour perturbation via Xu et al., ICLR 2021) |
| `RandGaussianNoise` | `RandGaussianNoised` | Additive Gaussian noise with per-element mean/std |
| `RandGaussianSharpen` | `RandGaussianSharpend` | Unsharp masking |
| `RandGaussianSmooth` | `RandGaussianSmoothd` | Separable Gaussian blur |
| `RandGibbsNoise` | `RandGibbsNoised` | FFT-based Gibbs ringing |
| `RandRicianNoise` | `RandRicianNoised` | Rician-distributed noise (MRI-specific) |
| `RandScaleIntensity` | `RandScaleIntensityd` | Multiply by random factor |
| `RandScaleIntensityFixedMean` | `RandScaleIntensityFixedMeand` | Scale while preserving mean |
| `RandShiftIntensity` | `RandShiftIntensityd` | Add random offset |
| `RandSimulateLowResolution` | `RandSimulateLowResolutiond` | Downsample/upsample simulation |
| `RandStdShiftIntensity` | `RandStdShiftIntensityd` | Shift by random multiple of per-sample std |
| `ScaleIntensity` | `ScaleIntensityd` | Rescale intensity to [minv, maxv], per element or per element x channel |

**Utility**

| Transform | Dict version | Description |
|-----------|-------------|-------------|
| `DivisiblePad` | `DivisiblePadd` | Pad spatial dims to be divisible by k |


## Recommended Defaults vs MONAI Parity

BatchAug's API mirrors MONAI, but some defaults differ. For the three transforms below, we believe MONAI's defaults have a subtle bug or undesirable behavior, so **BatchAug defaults to our recommended fix instead of MONAI's value**. Each of these is a single argument away from exact MONAI parity — the table below lists the override to pass if you need MONAI's behavior. [docs/defaults.md](https://github.com/halleewong/batchaug/blob/main/docs/defaults.md#other-differences-from-monai) lists the other differences, such as the default `padding_mode` of `RandAffine`.

| Transform | Argument | BatchAug default | MONAI parity |
|---|---|---|---|
| `RandSimulateLowResolution` | `downsample_mode` | `"nearest-exact"` | `"nearest"` |
| `RandGaussianSmooth` | `padding_mode` | `"reflect"` | `None` |
| `RandGaussianSharpen` | `padding_mode` | `"reflect"` | `None` |

### `RandSimulateLowResolution` — spatial shift from convention mismatch

MONAI's `downsample_mode="nearest"` paired with `upsample_mode="trilinear"` shifts the image by ~½ pixel on every down/up roundtrip because `"nearest"` uses corner-aligned indexing while `"trilinear"` is cell-centered:

![nearest/trilinear (MONAI default)](https://raw.githubusercontent.com/halleewong/batchaug/main/examples/gifs_brain/randsimulatelowresolution_nearest_trilinear.gif)

BatchAug defaults to **`downsample_mode="nearest-exact"`**, which is also cell-centered so the two steps compose cleanly — it keeps the blocky "nearest" look while reducing the shift to 0.05 px or less (zoom 0.6–0.9):

![nearest-exact/trilinear (BatchAug default)](https://raw.githubusercontent.com/halleewong/batchaug/main/examples/gifs_brain/randsimulatelowresolution_nearest-exact_trilinear.gif)

Pass `downsample_mode="nearest"` to reproduce MONAI exactly. Other shift-free options are `downsample_mode="trilinear"` or `"area"` (true cell-centered resamples, ~0 shift at all zooms, but smoother — no longer a true "nearest" downsample). See [docs/defaults.md](https://github.com/halleewong/batchaug/blob/main/docs/defaults.md) for a full shift table.

### `RandGaussianSmooth` / `RandGaussianSharpen` — dark edge halo from zero-padding

MONAI convolves with implicit zero-padding, so voxels within `kernel_size // 2` of a boundary average in zeros and pick up a dark halo (and an inverted bright halo on the unsharp-mask sharpen). BatchAug defaults to **`padding_mode="reflect"`**, which mirrors the volume across each boundary and removes the halo cleanly. The `padding_mode` argument also accepts `"replicate"`, `"constant"`, or `None` (implicit zero-padding = MONAI behavior).

![RandGaussianSmooth padding modes](https://raw.githubusercontent.com/halleewong/batchaug/main/examples/figs_padding/randgaussiansmooth_padding_modes.png)

![RandGaussianSharpen padding modes](https://raw.githubusercontent.com/halleewong/batchaug/main/examples/figs_padding/randgaussiansharpen_padding_modes.png)

Pass `padding_mode=None` to reproduce MONAI exactly.

## Citation

If you use BatchAug in your research, please cite the paper it was developed for:

```bibtex
@article{wong2026segmento,
  title={Segmento: Flexible In-Context Segmentation of 3D Biomedical Imaging Datasets},
  author={Wong, Hallee E. and Chollet, Etienne and Dey, Neel and Hoopes, Andrew and Guttag, John and Dalca, Adrian V.},
  journal={arXiv preprint arXiv:2612.18696},
  year={2026}
}
```

