## GPU memory

This page compares the peak GPU memory of BatchAug with [MONAI](https://github.com/Project-MONAI/MONAI) and [TorchIO](https://github.com/TorchIO-project/torchio) v2 (pre-release) when augmenting a batch of 5 volumes.

- **Simple intensity transforms** (scaling, shifting, contrast, bias field) and Rician noise use about half the memory of MONAI.
- **Affine and elastic transforms** use more memory than MONAI with 1 channel (1.3–2.1x), and slightly less with 4 or 8 channels.
- **Gaussian noise, sharpening and Gibbs noise** use more memory than MONAI: 1.5x for Gaussian noise, 2x for sharpening and 3.2x for Gibbs noise.
- **Compared with TorchIO**, BatchAug uses the same amount of memory or less for every transform that has a TorchIO counterpart.

### Results

Each cell is BatchAug's peak memory divided by the other library's. **Values below 1x mean BatchAug uses less memory.** Ranges cover 64³, 128³ and 256³ volumes and the channel counts shown.

| Transform | Channels<sup>1</sup> | BatchAug vs. MONAI | BatchAug vs. TorchIO |
|---|---|---|---|
| `ScaleIntensity` (over all channels) | 1, 4, 8 | 0.5x | 0.33x |
| `ScaleIntensity` (per channel) | 1, 4, 8 | 0.5x | – |
| `RandScaleIntensity`, `RandShiftIntensity`, `RandScaleIntensityFixedMean` | 1, 4, 8 | 0.5x | – |
| `RandStdShiftIntensity` | 1, 4, 8 | 0.56x | – |
| `RandAdjustContrast` | 1, 4, 8 | 0.5x | 0.33x |
| `RandBiasField` | 1, 4, 8 | 0.5x | 0.5x |
| `RandRicianNoise`<sup>2</sup> | 1, 4, 8 | 0.5x | 0.2x |
| `DivisiblePad` | 1, 4, 8 | 0.5x | 1.0x |
| `RandAxisFlip`, `RandRotate90` | 1, 4, 8 | 0.8x | – |
| `RandSimulateLowResolution` | 1, 4, 8 | 0.8–0.95x | 0.3–0.5x |
| `RandFlip` | 1, 4, 8 | 1.0x | 1.0x |
| `RandGaussianSmooth` | 1, 4, 8 | 1.0–1.1x | 0.6–0.7x |
| `RandAffine`, `RandRotate`, `RandZoom` | 1 | 1.8–2.1x | 0.8x |
| | 4, 8 | 0.8–0.95x | 0.65–0.7x |
| `Rand3DElastic` | 1 | 1.3–1.5x | 1.0x |
| | 4, 8 | 0.8–0.95x | 0.65–0.7x |
| `RandGaussianNoise` | 1, 4, 8 | 1.5x | 1.0x |
| `RandGaussianSharpen` | 1, 4, 8 | 1.9–2.1x | – |
| `RandGibbsNoise` | 1, 4, 8 | 3.1–3.2x | – |

<sup>1</sup> Every transform was tested with 1, 4 and 8 channels. Affine and elastic transforms have separate rows for 1 channel and for 4 or 8 channels because their ratios depend on the number of channels: they need a sampling grid that is the same size for any number of channels, so it accounts for more of the memory when there is only 1 channel.

<sup>2</sup> With the default `relative=False`. With `relative=True` or the PyTorch backend, `RandRicianNoise` also allocates two noise tensors the size of the input.

"–" means that TorchIO has no matching transform. Low resolution, contrast, bias field and elastic use different algorithms in TorchIO; see [torchio_comparison.md](torchio_comparison.md) for the differences.

### Setup

Measured on December 28, 2026 with BatchAug v0.2.0 (default `auto` backend, with Triton installed), MONAI 1.5.2, TorchIO 2.0.0a2 and PyTorch 2.6.0 on an NVIDIA L40S, using float32 inputs.

- **Measurement:** peak memory allocated by PyTorch on the GPU during a call, not counting the input tensors. Each value is the median of 20 calls, because the peak of some transforms depends on the sampled parameters. CPU memory is not included.
- **Inputs:** a volume and a segmentation for the geometric transforms and `DivisiblePad`, and a volume only for the others.
- **Probability:** every transform is applied to every batch element.
- **MONAI** transforms run on the GPU, one sample at a time, and the outputs are then stacked into a batch. The stacking is included: for many transforms MONAI's peak is about twice the input size, because the separate outputs and the stacked batch exist at the same time.
- **TorchIO** transforms run on the whole batch with `copy=False`, so its default deep copy of the input is not included.

To reproduce:

```
pip install --pre torchio==2.0.0a2
python examples/benchmark_memory.py
```
