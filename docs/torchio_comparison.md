## Comparison with TorchIO v2

[TorchIO](https://github.com/TorchIO-project/torchio) v2 (pre-release) can also augment a `(B, C, H, W, D)` batch on the GPU with [parameters sampled per batch element](https://docs.torchio.org/2.0/concepts/per-instance-augmentation/). This page compares its speed and behavior with BatchAug.

- **Similar speed** (0.8–1.0x) for affine and Gaussian blur at 128³ and 256³, and for elastic at 128³. Flip is also close (0.8–1.8x). TorchIO is slightly faster for some of these.
- **BatchAug is faster** for noise (57–527x), rescaling (16–146x), gamma (2.8–3.3x) and bias field (2.6–5.3x).
- **BatchAug is generally faster on many small volumes** (B=32, 64³), except for low resolution.
- **TorchIO is faster on two large volumes** (B=2, 256³) for elastic (0.6x).
- **TorchIO's `Normalize` and `Standardize` share statistics across the batch**, whereas BatchAug's `ScaleIntensity` rescales each element separately ([details](#intensity-statistics)).

These results are for TorchIO **2.0.0a2**, an alpha release, and may not hold for later versions.

### Per-transform timing

Each cell is BatchAug ms / TorchIO ms, with TorchIO time ÷ BatchAug time in parentheses. Values above 1x mean BatchAug is faster.

| BatchAug / TorchIO transform | B=5, C=4, 128³ | B=16, C=1, 128³ | B=32, C=1, 64³ | B=2, C=1, 256³ |
|---|---|---|---|---|
| `RandFlip` / `Flip` | 3.67 / 2.88 (0.8x) | 1.90 / 3.35 (1.8x) | 0.41 / 2.55 (6.2x) | 1.98 / 2.30 (1.2x) |
| `RandAffine` / `Affine` | 11.64 / 10.96 (0.9x) | 28.26 / 22.78 (0.8x) | 7.44 / 8.87 (1.2x) | 28.54 / 29.47 (1.0x) |
| `Rand3DElastic` / `ElasticDeformation`<sup>1</sup> | 12.12 / 12.50 (1.0x) | 33.25 / 28.54 (0.9x) | 5.89 / 16.71 (2.8x) | 52.40 / 33.70 (0.6x) |
| `RandGaussianSmooth` / `Blur` | 5.16 / 4.56 (0.9x) | 4.31 / 4.03 (0.9x) | 1.15 / 1.76 (1.5x) | 3.89 / 3.64 (0.9x) |
| `RandAdjustContrast` / `Gamma`<sup>2</sup> | 0.81 / 2.36 (2.9x) | 0.68 / 1.91 (2.8x) | 0.11 / 0.36 (3.3x) | 0.68 / 1.89 (2.8x) |
| `RandSimulateLowResolution` / `Anisotropy`<sup>3</sup> | 2.05 / 4.77 (2.3x) | 2.27 / 3.76 (1.7x) | 1.60 / 1.51 (0.9x) | 2.10 / 3.87 (1.8x) |
| `RandBiasField` / `BiasField`<sup>4</sup> | 0.60 / 1.58 (2.6x) | 0.47 / 1.38 (2.9x) | 0.09 / 0.48 (5.3x) | 0.49 / 1.38 (2.8x) |
| `ScaleIntensity` / `Normalize`<sup>5</sup> | 0.83 / 48.66 (59x) | 0.65 / 13.05 (20x) | 0.10 / 1.63 (16x) | 0.67 / 97.79 (146x) |
| `RandGaussianNoise` / `Noise` | 2.64 / 158.74 (60x) | 2.22 / 126.78 (57x) | 0.24 / 29.52 (123x) | 2.22 / 126.49 (57x) |
| `RandRicianNoise` / `Noise(rician=True)` | 0.60 / 316.30 (527x) | 0.48 / 252.70 (526x) | 0.15 / 58.58 (391x) | 0.48 / 252.30 (526x) |

Flip, affine and elastic are applied to a volume and a segmentation; the other transforms are applied to the volume only.

<sup>1</sup> Different algorithms. BatchAug smooths a dense random field, and TorchIO upsamples a 7×7×7 grid of control points. Parameters were chosen to match the smoothness and RMS displacement of the two fields (measured at 128³: 2.35 and 2.31 voxels). To keep the deformation the same relative to the volume, the smoothing sigma grows with volume size (4.3 voxels at 64³, 8.6 at 128³, 17.4 at 256³). BatchAug's blur kernel grows with sigma, which makes it slower at 256³; smaller sigmas are faster.

<sup>2</sup> BatchAug rescales to [0, 1] before applying gamma, following MONAI. TorchIO applies sign(x)·|x|^γ directly.

<sup>3</sup> BatchAug lowers the resolution along all three axes, and TorchIO along one randomly chosen axis.

<sup>4</sup> Different algorithms. BatchAug uses Legendre polynomials, and TorchIO upsamples coarse noise.

<sup>5</sup> TorchIO computes the input range from the first batch element only.

### Pipeline timing

BatchAug uses `Compose(lazy=True)`, and TorchIO uses `Compose(copy=False)`.

| Pipeline | B=5, C=4, 128³ | B=16, C=1, 128³ | B=32, C=1, 64³ | B=2, C=1, 256³ |
|---|---|---|---|---|
| flip → affine → gamma → blur | 17.55 / 20.36 (1.2x) | 33.43 / 31.83 (1.0x) | 9.10 / 13.28 (1.5x) | 33.59 / 38.02 (1.1x) |
| flip → affine → rescale → noise | 15.02 / 230.89 (15x) | 31.22 / 168.66 (5.4x) | 8.21 / 42.47 (5.2x) | 31.58 / 270.96 (8.6x) |

The first pipeline takes about the same time in both libraries at 128³ and 256³. The gap in the second comes mostly from the rescale and noise steps.

### Why noise and rescaling differ

- **Noise:** TorchIO 2.0.0a2 samples noise with a CPU random generator and copies it to the GPU. BatchAug samples it on the GPU. TorchIO's time for this step therefore also depends on the CPU.
- **Rescaling:** TorchIO's `Normalize` finds the input range with a general quantile computation, which supports percentile clipping. BatchAug's `ScaleIntensity` only computes the minimum and maximum.

### Intensity statistics

In TorchIO 2.0.0a2, `Normalize` (when the input range is not given) and `Standardize` compute statistics from the first element and apply them to the whole batch. This matters when elements have different intensity ranges. The table shows a batch of four uniform random volumes with ranges [0, 1], [0, 10], [0, 100] and [0, 1000]:

| Input range | BatchAug `ScaleIntensity` mean | TorchIO `Normalize` mean | TorchIO `Standardize` mean, std |
|---|---|---|---|
| [0, 1] | 0.50 | 0.50 | 0.00, 1.00 |
| [0, 10] | 0.50 | 0.95 | 15.51, 9.95 |
| [0, 100] | 0.50 | 1.00 | 171.54, 99.29 |
| [0, 1000] | 0.50 | 1.00 | 1724.65, 997.22 |

Applying these TorchIO transforms to each subject before batching avoids the issue.

### Setup

Measured on December 29, 2026 with BatchAug v0.2.0 (default backends), TorchIO 2.0.0a2 and PyTorch 2.6.0 on an NVIDIA L40S with 16 CPU cores (Intel Xeon Gold 6438Y+), using float32 inputs.

- **Measurement:** each value is the median of 3 runs, and each run reports the median of 10 calls after 3 warmup calls.
- **Variability:** the 3 runs were consecutive in one job and agreed closely, but BatchAug's flip times differed by up to 25% from those of an earlier job on the same node.
- **TorchIO** transforms ran with `copy=False`, so its default deep copy of the input is not included.

To reproduce:

```
pip install --pre torchio==2.0.0a2
python examples/benchmark_torchio.py
```
