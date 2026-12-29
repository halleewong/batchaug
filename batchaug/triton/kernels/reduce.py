"""Triton kernel for batched min/max reduction."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_GRID_DIM = 65535
REDUCE_BLOCK_SIZE = 4096
# Up to this size (64^3), launching a second reduction over the tiles costs more
# time than splitting the group saves.
_MAX_SINGLE_TILE = 2**18


def reduction_tile_size(N_per_group: int) -> int:
    """Elements reduced by one program.

    Small groups are a single tile. Larger ones are split into tiles of one block,
    doubled until the number of tiles fits in a grid dimension.
    """
    if N_per_group <= _MAX_SINGLE_TILE:
        return N_per_group
    tile_size = REDUCE_BLOCK_SIZE
    while triton.cdiv(N_per_group, tile_size) > _MAX_GRID_DIM:
        tile_size *= 2
    return tile_size


@triton.jit
def _minmax_reduce_kernel(
    input_ptr,
    mins_ptr,
    maxs_ptr,
    N_per_group,
    n_tiles,
    TILE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute the min and max of one tile of one group.

    Grid: (n_groups, n_tiles).

    Args:
        input_ptr: Pointer to contiguous input, shape (n_groups, N_per_group).
        mins_ptr: (n_groups, n_tiles) output min values.
        maxs_ptr: (n_groups, n_tiles) output max values.
        N_per_group: Elements per reduction group.
        n_tiles: Tiles per group, cdiv(N_per_group, TILE_SIZE).
        TILE_SIZE: Elements reduced by one program.
        BLOCK_SIZE: Elements loaded at a time.
    """
    group_id = tl.program_id(0)
    tile_id = tl.program_id(1)

    base = group_id * N_per_group

    local_min = tl.full([BLOCK_SIZE], value=float("inf"), dtype=tl.float32)
    local_max = tl.full([BLOCK_SIZE], value=float("-inf"), dtype=tl.float32)

    for start in range(0, TILE_SIZE, BLOCK_SIZE):
        offsets = tile_id * TILE_SIZE + start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N_per_group
        vals = tl.load(input_ptr + base + offsets, mask=mask, other=0.0).to(tl.float32)
        # Exclude NaN explicitly: a tile of only NaN must give (inf, -inf), because
        # amin/amax over the tiles would propagate a NaN to the whole group.
        valid = mask & (vals == vals)
        local_min = tl.where(valid, tl.minimum(local_min, vals), local_min)
        local_max = tl.where(valid, tl.maximum(local_max, vals), local_max)

    out = group_id * n_tiles + tile_id
    tl.store(mins_ptr + out, tl.min(local_min, axis=0))
    tl.store(maxs_ptr + out, tl.max(local_max, axis=0))


def batched_minmax(
    tensor: torch.Tensor, n_groups: int, N_per_group: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute min/max over the last ``N_per_group`` elements per group.

    The tensor is viewed as ``(n_groups, N_per_group)`` (must be contiguous).
    Large groups are split into tiles that are reduced in parallel, so a few large
    groups use the GPU as fully as many small ones. NaNs are ignored; a group with
    only NaNs gives ``(inf, -inf)``.

    Returns:
        (mins, maxs) each of shape ``(n_groups,)`` in float32.
    """
    assert tensor.is_contiguous()
    TILE_SIZE = reduction_tile_size(N_per_group)
    n_tiles = triton.cdiv(N_per_group, TILE_SIZE)
    mins = torch.empty(n_groups * n_tiles, device=tensor.device, dtype=torch.float32)
    maxs = torch.empty(n_groups * n_tiles, device=tensor.device, dtype=torch.float32)

    _minmax_reduce_kernel[(n_groups, n_tiles)](
        tensor,
        mins,
        maxs,
        N_per_group,
        n_tiles,
        TILE_SIZE=TILE_SIZE,
        BLOCK_SIZE=REDUCE_BLOCK_SIZE,
    )
    if n_tiles == 1:
        return mins, maxs
    shape = (n_groups, n_tiles)
    return mins.view(shape).amin(dim=1), maxs.view(shape).amax(dim=1)
