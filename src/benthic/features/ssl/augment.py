"""Dihedral group D4 lossless 90-degree rotation and flip augmentations.

Applies exact pixel-level transformations on the last two spatial axes ``(-2, -1)``
for both NumPy arrays and PyTorch tensors.

# docs/specs/02-features.md §M2b.4 (D4 augmentation)
"""

from __future__ import annotations

from typing import TypeVar

import numpy as np
import torch

ArrayT = TypeVar("ArrayT", np.ndarray, torch.Tensor)
NUM_D4_OPS: int = 8


def apply_d4(x: ArrayT, op_id: int) -> ArrayT:
    """Apply D4 transform ``op_id`` (0..7) to the last two spatial axes ``(H, W)``.

    Convention:
      - ``op_id in 0..3``: ``k = op_id`` counter-clockwise 90-deg rotations.
      - ``op_id in 4..7``: horizontal flip (last axis), then ``k = op_id - 4`` CCW 90-deg rotations.
    """
    if not (0 <= op_id < NUM_D4_OPS):
        raise ValueError(f"op_id must be in 0..7, got {op_id}.")
    do_flip = op_id >= 4
    k = op_id % 4

    if isinstance(x, np.ndarray):
        out = np.flip(x, axis=-1) if do_flip else x
        if k > 0:
            out = np.rot90(out, k=k, axes=(-2, -1))
        return np.ascontiguousarray(out)

    out_t = torch.flip(x, dims=(-1,)) if do_flip else x
    if k > 0:
        out_t = torch.rot90(out_t, k=k, dims=(-2, -1))
    return out_t.contiguous()


def inverse_d4(x: ArrayT, op_id: int) -> ArrayT:
    """Apply exact inverse of ``apply_d4(..., op_id)``."""
    if not (0 <= op_id < NUM_D4_OPS):
        raise ValueError(f"op_id must be in 0..7, got {op_id}.")
    do_flip = op_id >= 4
    k_inv = (-op_id) % 4

    if isinstance(x, np.ndarray):
        out = np.rot90(x, k=k_inv, axes=(-2, -1)) if k_inv > 0 else x
        if do_flip:
            out = np.flip(out, axis=-1)
        return np.ascontiguousarray(out)

    out_t = torch.rot90(x, k=k_inv, dims=(-2, -1)) if k_inv > 0 else x
    if do_flip:
        out_t = torch.flip(out_t, dims=(-1,))
    return out_t.contiguous()


def apply_d4_batch(
    patches: np.ndarray,
    masks: np.ndarray,
    op_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply per-sample D4 transforms ``op_ids (B,)`` identically to ``patches`` and ``masks``."""
    if patches.shape[0] != masks.shape[0] or patches.shape[0] != op_ids.shape[0]:
        raise ValueError("Batch size mismatch between patches, masks, and op_ids.")
    out_p = np.empty_like(patches)
    out_m = np.empty_like(masks)
    for op in range(NUM_D4_OPS):
        sel = op_ids == op
        if np.any(sel):
            out_p[sel] = apply_d4(patches[sel], op)
            out_m[sel] = apply_d4(masks[sel], op)
    return out_p, out_m
