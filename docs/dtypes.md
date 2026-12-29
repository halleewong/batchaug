# Data Types: `float32` and `bfloat16`

Every transform accepts both `float32` and `bfloat16` inputs and **returns a tensor of the same dtype as the input**. There is no silent upcast leaking into the output — if you pass `bfloat16` in, you get `bfloat16` out.

```python
vol = torch.rand(4, 3, 16, 16, 16, device="cuda", dtype=torch.bfloat16)
out = batchaug.RandAdjustContrast(prob=1.0)(vol)
assert out.dtype == torch.bfloat16   # preserved
```

## How precision is handled internally

Half precision (`bfloat16`, `float16`) has too few mantissa bits for some operations: `pow`, FFT, convolution accumulation, and grid resampling can overflow, lose accuracy, or produce `NaN`/`inf`. For those operations BatchAug upcasts a **transient working copy** to `float32`, does the math in `float32`, then casts the result back to the input dtype:

```python
# contrast.py
work = tensor.float()                                          # bf16 → fp32 (copy)
result = (normalized.pow(gamma) * img_range + mins).to(tensor.dtype)   # fp32 → bf16
```

The kernels and sampling grids themselves are always constructed in `float32` (e.g. `torch.eye(4, dtype=torch.float32)`, `linspace(..., dtype=torch.float32)`), so a `bfloat16` tensor is never multiplied against `bfloat16` weights — the fragile arithmetic always runs in `float32`.

Cheap elementwise operations (add, multiply) are numerically safe in half precision, so those transforms skip the upcast and operate directly in the input dtype. There, any `float32` parameters are cast **down** to the tensor dtype before the operation (`factor.to(tensor.dtype)`).

**Net effect:** compute precision is `float32` where it matters; storage and output precision match the input. Transforms that upcast do not run faster with `bfloat16` inputs, because the math still runs in `float32`. The input and output tensors take half the memory, but the temporary `float32` tensors can cancel most or all of that saving in the peak (see [Effect on peak memory](#effect-on-peak-memory)).

## Per-transform behavior

The table describes the PyTorch backend. Dictionary versions (`RandAffined`, etc.) behave the same way as the transform they wrap.

| Transform | Internal compute | Why |
|-----------|------------------|-----|
| **ScaleIntensity** | input dtype | min/max + divide are safe in half |
| **RandScaleIntensity** | input dtype | scalar multiply |
| **RandShiftIntensity** | input dtype | scalar add |
| **RandGaussianNoise** | input dtype | tensor add |
| **RandSimulateLowResolution** | input dtype | `F.interpolate` supports half precision |
| **RandAxisFlip** / **RandFlip** | input dtype (exact) | `torch.flip` — pure index reordering, no arithmetic |
| **RandAdjustContrast** | upcast → fp32 | `pow()` is fragile in half |
| **RandStdShiftIntensity** | upcast → fp32 | per-sample std reduction |
| **RandScaleIntensityFixedMean** | upcast → fp32 | per-sample mean reduction |
| **RandRicianNoise** | upcast → fp32 | `pow()` + `sqrt()` |
| **RandGaussianSmooth** | upcast → fp32 | conv3d accumulation |
| **RandGaussianSharpen** | upcast → fp32 for the blurs; input dtype for the final combination | conv3d accumulation; the unsharp-mask step is add/multiply |
| **RandGibbsNoise** | upcast → fp32 | FFT precision |
| **RandBiasField** | upcast → fp32 | Legendre basis multiply |
| **RandConv** | upcast → fp32 | conv3d accumulation |
| **RandRotate90** | input dtype (exact) if the rotation plane is square; otherwise upcast → fp32 | `torch.rot90` only reorders voxels; non-square planes use `grid_sample` |
| **RandZoom** | upcast → fp32 | `grid_sample` |
| **RandRotate** | upcast → fp32 | `grid_sample` (subclass of `RandAffine`) |
| **RandAffine** | upcast → fp32 | `grid_sample` |
| **Rand3DElastic** | upcast → fp32 | `grid_sample` |
| **DivisiblePad** | input dtype | `F.pad` — no arithmetic |

With the Triton backend (the default when Triton is available), `ScaleIntensity`, `RandScaleIntensity`, and `RandShiftIntensity` also compute in `float32`: the kernels load each voxel as `float32` and write the result in the input dtype.

`Compose` (eager and lazy) preserves the input dtype the same way; in lazy mode the fused affine is accumulated in `float32` and the single `grid_sample` casts back at the end.

## Effect on peak memory

`bfloat16` volumes take half the memory of `float32` volumes, but the peak memory during a transform falls by half only if the transform makes no large `float32` tensors. In a pipeline, the transform with the highest peak sets the overall peak.

The peaks in MB are for a **batch of 5 single-channel 128³ volumes**. The ratios in the last column cover 64³, 128³ and 256³ volumes with 1, 4 and 8 channels, also with a batch size of 5.

| Transform | `float32` peak (MB) | `bfloat16` peak (MB) | `bfloat16` / `float32`, including inputs |
|---|---|---|---|
| `RandRotate90` | 128 | 64 | 0.50x |
| `RandFlip` | 160 | 80 | 0.50x |
| `RandAdjustContrast`, `RandBiasField`, `RandScaleIntensity`, `RandShiftIntensity`, `ScaleIntensity` | 40 | 20 | 0.50x |
| `DivisiblePad` | 114 | 57 | 0.50x |
| `RandSimulateLowResolution` | 63 | 31 | 0.49–0.50x |
| `RandAxisFlip` | 128 | 64 | 0.48–0.54x |
| `RandGaussianSharpen` | 160 | 102 | 0.60–0.62x |
| `RandGaussianNoise` | 120 | 80 | 0.62x |
| `RandGaussianSmooth` | 84 | 84 | 0.84x |
| `RandAffine`, `RandRotate`, `RandZoom` | 320 | 300 | 0.72–0.85x |
| `Rand3DElastic` | 400 | 400 | 0.72–0.92x |
| `RandConv` | 80 | 100 | 1.00x |
| `RandRicianNoise` | 120 | 140 | 1.00x |
| `RandScaleIntensityFixedMean`, `RandStdShiftIntensity` | 40 | 60 | 1.00x |
| `RandGibbsNoise` | 410 | 450 | 1.04–1.05x |

- **Peak (MB)** does not count the input tensors, as in [memory.md](memory.md). The inputs take 40 MB in `float32` and 20 MB in `bfloat16`, or twice that for the geometric transforms and `DivisiblePad`, which also transform a segmentation.
- **The last column** adds the input tensors to both peaks. Below 1x means `bfloat16` uses less memory.
- **Backend:** measured with the Triton backend. With the PyTorch backend, `RandAdjustContrast` and `RandBiasField` make full `float32` copies, so they save little or nothing.

Measured on December 29, 2026 with BatchAug v0.2.0 and PyTorch 2.6.0 on an NVIDIA L40S; each value is the median of 20 calls. To reproduce, run `examples/benchmark_memory.py` with `--dtype float32` and `--dtype bfloat16`.

## Testing

Each transform has a `bfloat16` test, and most use the shared `vol_bf16` fixture (`tests/conftest.py`). For every transform that upcasts to `float32`, the test asserts all three of:

```python
assert result.dtype == torch.bfloat16        # output dtype preserved
assert not torch.isnan(result).any()         # upcast prevents NaN
assert not torch.isinf(result).any()
```

The full pipeline (eager and lazy) is covered by `TestFullPipelineBfloat16` in `tests/test_integration.py`.
