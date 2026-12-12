"""Leak-free spatial block splitting for benthic habitat tiles.

Implements docs/specs/01-data.md §4 (spatial block split).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from benthic.common import make_rng

RATIO_SUM_ATOL: float = 1e-6


def tile_block_id(
    row: int,
    col: int,
    patch_px: int,
    block_px: int,
) -> tuple[int, int] | None:
    """Return ``(block_r, block_c)`` if the full tile falls inside one block, else ``None``."""
    half = patch_px // 2
    r0 = row - half
    r1 = r0 + patch_px
    c0 = col - half
    c1 = c0 + patch_px

    br0 = r0 // block_px
    br1 = (r1 - 1) // block_px
    bc0 = c0 // block_px
    bc1 = (c1 - 1) // block_px
    if br0 == br1 and bc0 == bc1:
        return (int(br0), int(bc0))
    return None


def assign_spatial_blocks(
    block_ids: Iterable[tuple[int, int]],
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
) -> dict[tuple[int, int], str]:
    """Deterministically assign unique spatial blocks to ``train`` / ``val`` / ``test``."""
    train_r, val_r, test_r = ratios
    if any(r < 0.0 for r in ratios):
        raise ValueError(f"Split ratios must be non-negative, got {ratios}.")
    if abs((train_r + val_r + test_r) - 1.0) > RATIO_SUM_ATOL:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}.")

    unique_blocks = sorted(set(block_ids))
    n_blocks = len(unique_blocks)
    if n_blocks == 0:
        return {}

    rng = make_rng(seed)
    perm = rng.permutation(n_blocks)

    n_train = int(round(n_blocks * train_r))
    n_val = int(round(n_blocks * val_r))
    # Guarantee all three splits receive at least one block when feasible
    if n_blocks >= 3:
        if train_r > 0 and n_train == 0:
            n_train = 1
        if val_r > 0 and n_val == 0:
            n_val = 1
        if test_r > 0 and (n_train + n_val) >= n_blocks:
            if n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1

    assignment: dict[tuple[int, int], str] = {}
    for rank, idx in enumerate(perm):
        blk = unique_blocks[int(idx)]
        if rank < n_train:
            assignment[blk] = "train"
        elif rank < n_train + n_val:
            assignment[blk] = "val"
        else:
            assignment[blk] = "test"
    return assignment


def verify_no_pixel_overlap(tiles_df: pd.DataFrame, patch_px: int) -> bool:
    """Return ``True`` iff no pixel ``(r, c)`` appears in tiles from two different splits."""
    half = patch_px // 2
    split_pixels: dict[str, set[tuple[int, int]]] = {}
    for split_name, grp in tiles_df.groupby("split"):
        pix_set: set[tuple[int, int]] = set()
        for row, col in zip(grp["row"].to_numpy(), grp["col"].to_numpy(), strict=True):
            r0 = int(row) - half
            c0 = int(col) - half
            for r in range(r0, r0 + patch_px):
                for c in range(c0, c0 + patch_px):
                    pix_set.add((r, c))
        split_pixels[str(split_name)] = pix_set

    names = list(split_pixels.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if not split_pixels[names[i]].isdisjoint(split_pixels[names[j]]):
                return False
    return True
