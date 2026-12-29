"""Tests for the tiled Triton reductions."""
import pytest
import torch
import triton

from batchaug.triton.kernels.reduce import batched_minmax, reduction_tile_size
from batchaug.triton.kernels.scale_shift import batched_sum_sumsq

# Around one 4096-element block, and around 2**18, above which groups are split into tiles.
SIZES = [1, 1000, 4096, 4097, 2**18, 2**18 + 1, 300_007]
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("N", SIZES)
@pytest.mark.parametrize("shift", [-10.0, 0.0, 10.0])
def test_minmax_matches_torch(N, dtype, shift):
    """Exact match; the shifts make all values one sign, so padding would show up."""
    x = (torch.randn(3, N, device="cuda") + shift).to(dtype)
    mins, maxs = batched_minmax(x, 3, N)
    assert mins.dtype == maxs.dtype == torch.float32
    assert torch.equal(mins, x.float().amin(dim=1))
    assert torch.equal(maxs, x.float().amax(dim=1))


@pytest.mark.parametrize("position", [0, 4095, 4096, 300_006])
def test_minmax_extremes_at_tile_edges(position):
    x = torch.zeros(2, 300_007, device="cuda")
    x[0, position] = 5.0
    x[1, position] = -5.0
    mins, maxs = batched_minmax(x, 2, 300_007)
    assert mins.tolist() == [0.0, -5.0]
    assert maxs.tolist() == [5.0, 0.0]


@pytest.mark.parametrize("N", [10_000, 300_007])
def test_minmax_constant(N):
    x = torch.full((2, N), 3.14, device="cuda")
    mins, maxs = batched_minmax(x, 2, N)
    assert torch.equal(mins, x[:, 0])
    assert torch.equal(maxs, x[:, 0])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("N", [100_003, 300_007])  # single tile, split into tiles
def test_minmax_ignores_nan(N, dtype):
    x = torch.randn(3, N, device="cuda").to(dtype)
    x[0, ::7] = float("nan")  # scattered
    x[1, 4096:8192] = float("nan")  # one whole block
    x[2] = float("nan")  # whole group: no valid values
    mins, maxs = batched_minmax(x, 3, N)
    isnan = x.isnan()
    assert torch.equal(mins, x.float().masked_fill(isnan, float("inf")).amin(dim=1))
    assert torch.equal(maxs, x.float().masked_fill(isnan, float("-inf")).amax(dim=1))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("N", SIZES)
def test_sum_sumsq_matches_float64(N, dtype):
    x = torch.rand(3, N, device="cuda").to(dtype)
    sums, sumsqs = batched_sum_sumsq(x, 3, N)
    assert torch.allclose(sums.double(), x.double().sum(dim=1), rtol=1e-6)
    assert torch.allclose(sumsqs.double(), x.double().square().sum(dim=1), rtol=1e-6)


@pytest.mark.parametrize("N", [1, 2**18, 2**18 + 1, 65535 * 4096, 65535 * 4096 + 1, 2**31])
def test_tile_size_respects_grid_limit(N):
    assert triton.cdiv(N, reduction_tile_size(N)) <= 65535
