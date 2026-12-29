# BatchAug examples

Benchmark scripts, a visualization notebook, and the images used in the documentation.

## Benchmarks

All scripts need a CUDA GPU. Install BatchAug and MONAI from the root of the repository with `pip install -e ".[test]"`. Scripts marked "TorchIO" also need TorchIO v2: `pip install --pre torchio==2.0.0a2`.

| Script | Compares | Also needs | Results |
|---|---|---|---|
| [benchmark_time.py](benchmark_time.py) | Time per transform: MONAI vs BatchAug | | [README](../README.md#benchmarks) |
| [benchmark_triton.py](benchmark_triton.py) | Time per transform: PyTorch vs Triton backend | | [README](../README.md#benchmarks) |
| [benchmark_torchio.py](benchmark_torchio.py) | Time per transform and pipeline: TorchIO v2 vs BatchAug | TorchIO | [torchio_comparison.md](../docs/torchio_comparison.md) |
| [benchmark_memory.py](benchmark_memory.py) | Peak GPU memory per transform: MONAI and TorchIO v2 vs BatchAug | TorchIO | [memory.md](../docs/memory.md), [dtypes.md](../docs/dtypes.md) |
| [benchmark_pipeline.py](benchmark_pipeline.py) | Time and peak memory of a full pipeline: MONAI vs BatchAug, with and without `lazy=True` | | |
| [benchmark_triton_pipeline.py](benchmark_triton_pipeline.py) | Time and peak memory of a full pipeline: MONAI vs BatchAug with PyTorch only vs BatchAug with default backends | | |

To run the configuration used for the MONAI table in the main README:

```
python examples/benchmark_time.py --spatial_sizes 128 --channels 4
```

Use `--help` to see the options of each script. [run_all_benchmarks.sh](run_all_benchmarks.sh) runs every benchmark except `benchmark_torchio.py`.

## Notebook

[visualization.ipynb](visualization.ipynb) applies each transform to two brain MRI volumes. The plots are saved in the notebook, so you can view them without running it.

To run it, install [neurite](https://github.com/adalca/neurite) and nibabel. The notebook downloads two subjects of the [neurite-oasis](https://github.com/adalca/medical-datasets/blob/master/neurite-oasis.md) dataset into `examples/data/`. It sets a random seed, so running all cells in order reproduces the saved plots. Results may differ slightly with other GPUs or package versions.

## Images

- `gifs_brain/`: images shown in the [gallery](../docs/gallery.md) and the main README
- `figs_padding/`: comparison of padding modes for `RandGaussianSmooth` and `RandGaussianSharpen`, and the script that makes it
