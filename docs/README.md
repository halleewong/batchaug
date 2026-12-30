# BatchAug documentation

See the [main README](../README.md) for installation, usage and benchmarks against MONAI.

**Using the transforms**

| Page | Contents |
|---|---|
| [transforms.md](transforms.md) | Arguments and defaults of every transform and `Compose` |
| [gallery.md](gallery.md) | Example images for each random transform, with the code used to create them |
| [sampling.md](sampling.md) | How random parameters are sampled across the batch, channels and dictionary keys |
| [defaults.md](defaults.md) | Where BatchAug's defaults differ from MONAI's, and how to match MONAI exactly |
| [dtypes.md](dtypes.md) | How `float32` and `bfloat16` inputs are handled |

**Comparisons with other libraries**

| Page | Contents |
|---|---|
| [memory.md](memory.md) | Peak GPU memory compared with MONAI and TorchIO |
| [torchio_comparison.md](torchio_comparison.md) | Speed and behavior compared with TorchIO v2 |
