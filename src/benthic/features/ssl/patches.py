"""Acoustic patch extraction, validity masks, and split-domain isolation.

Never opens ``valid.tif``, ``label.tif``, or ``bs_source.tif`` (leakage prohibition).
Input validity is strictly ``isfinite(bathy) & isfinite(bs)`` for all variants.

# docs/specs/02-features.md §M2b.2, §M2b.4
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VALID_VARIANTS: tuple[str, ...] = ("depth_bs", "depth")
_MIN_RELIEF_SCALE: float = 1e-6


def _padded_window_sum(mask: np.ndarray, patch_px: int) -> np.ndarray:
    """Return ``(H, W)`` sum of ``mask`` inside ``patch_px x patch_px`` centered at ``(r, c)``.

    Center convention matches ``src/benthic/data/tiles.py``:
      ``half = patch_px // 2``, rows ``r - half .. r - half + patch_px - 1``.
    Out-of-bounds pixels contribute 0.
    """
    half = patch_px // 2
    pad_top = half
    pad_bottom = patch_px - half - 1
    pad_left = half
    pad_right = patch_px - half - 1

    padded = np.pad(
        mask.astype(np.int64),
        ((pad_top, pad_bottom), (pad_left, pad_right)),
        mode="constant",
        constant_values=0,
    )
    ph, pw = padded.shape
    integral = np.zeros((ph + 1, pw + 1), dtype=np.int64)
    integral[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    return (
        integral[patch_px:, patch_px:]
        - integral[:-patch_px, patch_px:]
        - integral[patch_px:, :-patch_px]
        + integral[:-patch_px, :-patch_px]
    )


def compute_input_valid_mask(bathy: np.ndarray, bs: np.ndarray) -> np.ndarray:
    """Compute acoustic input validity mask ``isfinite(bathy) & isfinite(bs)``."""
    if bathy.shape != bs.shape or bathy.ndim != 2:
        raise ValueError(f"Expected matching 2D bathy/bs shapes, got {bathy.shape} vs {bs.shape}.")
    return np.isfinite(bathy) & np.isfinite(bs)


def compute_valid_center_mask(
    bathy: np.ndarray,
    bs: np.ndarray,
    *,
    patch_px: int = 32,
    max_invalid_frac: float = 0.10,
) -> np.ndarray:
    """Return 2D boolean mask of valid patch centers obeying §M2b.2 rules.

    A center ``(r, c)`` is valid iff:
      1. ``input_valid[r, c]`` is True, and
      2. ``invalid_count / (patch_px * patch_px) <= max_invalid_frac`` (OOB pixels are invalid).
    """
    if patch_px < 1:
        raise ValueError(f"patch_px must be >= 1, got {patch_px}.")
    if not (0.0 <= max_invalid_frac < 1.0):
        raise ValueError(f"max_invalid_frac must lie in [0, 1), got {max_invalid_frac}.")

    input_valid = compute_input_valid_mask(bathy, bs)
    total_px = patch_px * patch_px
    max_invalid_px = int(np.floor(max_invalid_frac * total_px + 1e-12))
    min_valid_px = total_px - max_invalid_px

    valid_counts = _padded_window_sum(input_valid, patch_px=patch_px)
    return input_valid & (valid_counts >= min_valid_px)


def compute_split_candidate_mask(
    bathy: np.ndarray,
    bs: np.ndarray,
    tiles_df: pd.DataFrame,
    *,
    split: str,
    patch_px: int = 32,
    max_invalid_frac: float = 0.10,
) -> np.ndarray:
    """Return 2D boolean mask of SSL candidate centers strictly inside ``split`` tile footprints.

    A center ``(r, c)`` is eligible iff:
      1. It passes ``compute_valid_center_mask``, and
      2. ALL ``patch_px x patch_px`` pixels lie inside the union of ``split`` tile footprints.
    """
    h, w = bathy.shape
    half = patch_px // 2
    sub = tiles_df[tiles_df["split"] == split]
    if len(sub) == 0:
        return np.zeros((h, w), dtype=bool)

    domain_mask = np.zeros((h, w), dtype=bool)
    rows = sub["row"].to_numpy(dtype=np.int64)
    cols = sub["col"].to_numpy(dtype=np.int64)
    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        r0 = max(0, r - half)
        r1 = min(h, r - half + patch_px)
        c0 = max(0, c - half)
        c1 = min(w, c - half + patch_px)
        domain_mask[r0:r1, c0:c1] = True

    in_domain_counts = _padded_window_sum(domain_mask, patch_px=patch_px)
    all_inside = in_domain_counts == (patch_px * patch_px)
    valid_centers = compute_valid_center_mask(
        bathy, bs, patch_px=patch_px, max_invalid_frac=max_invalid_frac
    )
    return valid_centers & all_inside


def extract_patch_batch(
    bathy: np.ndarray,
    bs: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    patch_px: int = 32,
    relief_scale_m: float = 1.0,
    variant: str = "depth_bs",
    bathy_pad: np.ndarray | None = None,
    bs_pad: np.ndarray | None = None,
    valid_pad: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized patches ``(B, C, P, P)`` float32 and masks ``(B, 1, P, P)`` bool.

    Invalid and out-of-bounds pixels are masked out (``mask=False``) and filled with ``0.0``
    after local-relief subtraction. Optional pre-padded arrays avoid repeated padding in loops.
    """
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VALID_VARIANTS}.")
    if relief_scale_m <= 0.0:
        raise ValueError(f"relief_scale_m must be > 0, got {relief_scale_m}.")

    half = patch_px // 2
    pad_top = half
    pad_bottom = patch_px - half - 1
    pad_left = half
    pad_right = patch_px - half - 1

    if bathy_pad is None or bs_pad is None or valid_pad is None:
        input_valid = compute_input_valid_mask(bathy, bs)
        bathy_clean = np.where(input_valid, bathy, 0.0).astype(np.float32, copy=False)
        bs_clean = np.where(input_valid, bs, 0.0).astype(np.float32, copy=False)
        pad_width = ((pad_top, pad_bottom), (pad_left, pad_right))
        bathy_pad = np.pad(bathy_clean, pad_width, mode="constant", constant_values=0.0)
        bs_pad = np.pad(bs_clean, pad_width, mode="constant", constant_values=0.0)
        valid_pad = np.pad(input_valid, pad_width, mode="constant", constant_values=False)

    r_arr = np.asarray(rows, dtype=np.int64)
    c_arr = np.asarray(cols, dtype=np.int64)
    offsets = np.arange(patch_px, dtype=np.int64)

    # Vectorized 2D window gather: shape (B, P, P)
    rr = r_arr[:, None, None] + offsets[None, :, None]
    cc = c_arr[:, None, None] + offsets[None, None, :]

    p_bathy = bathy_pad[rr, cc]
    p_valid = valid_pad[rr, cc]

    # Local relief: subtract valid-pixel mean per patch, divide by relief_scale_m, zero-fill invalid
    valid_f = p_valid.astype(np.float32)
    valid_counts = np.maximum(valid_f.sum(axis=(1, 2), keepdims=True), 1.0)
    mean_bathy = (p_bathy * valid_f).sum(axis=(1, 2), keepdims=True) / valid_counts
    relief = np.where(p_valid, (p_bathy - mean_bathy) / np.float32(relief_scale_m), np.float32(0.0))

    masks = p_valid[:, None, :, :]
    if variant == "depth":
        patches = relief[:, None, :, :].astype(np.float32, copy=False)
    else:
        p_bs = bs_pad[rr, cc]
        bs_filled = np.where(p_valid, p_bs, np.float32(0.0))
        patches = np.stack([relief, bs_filled], axis=1).astype(np.float32, copy=False)

    return patches, masks


def prepare_padded_rasters(
    bathy: np.ndarray,
    bs: np.ndarray,
    patch_px: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-pad ``bathy``, ``bs``, and ``input_valid`` once for fast batched patch extraction."""
    half = patch_px // 2
    pad_width = ((half, patch_px - half - 1), (half, patch_px - half - 1))
    input_valid = compute_input_valid_mask(bathy, bs)
    bathy_clean = np.where(input_valid, bathy, 0.0).astype(np.float32, copy=False)
    bs_clean = np.where(input_valid, bs, 0.0).astype(np.float32, copy=False)
    bathy_pad = np.pad(bathy_clean, pad_width, mode="constant", constant_values=0.0)
    bs_pad = np.pad(bs_clean, pad_width, mode="constant", constant_values=0.0)
    valid_pad = np.pad(input_valid, pad_width, mode="constant", constant_values=False)
    return bathy_pad, bs_pad, valid_pad


def compute_relief_scale(
    bathy: np.ndarray,
    bs: np.ndarray,
    cand_rows: np.ndarray,
    cand_cols: np.ndarray,
    *,
    patch_px: int = 32,
    n_samples: int = 50000,
    seed: int = 42,
    batch_size: int = 2048,
) -> float:
    """Compute ``relief_scale_m`` = std of local relief over valid pixels of training patches."""
    n_total = len(cand_rows)
    if n_total == 0:
        raise ValueError("Cannot compute relief_scale_m from zero candidate patches.")

    if n_total > n_samples:
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(n_total, size=n_samples, replace=False)
        sel_rows = cand_rows[idx]
        sel_cols = cand_cols[idx]
    else:
        sel_rows = cand_rows
        sel_cols = cand_cols

    bathy_pad, bs_pad, valid_pad = prepare_padded_rasters(bathy, bs, patch_px=patch_px)
    sum_sq = 0.0
    total_valid = 0

    for start in range(0, len(sel_rows), batch_size):
        end = min(start + batch_size, len(sel_rows))
        patches, masks = extract_patch_batch(
            bathy,
            bs,
            sel_rows[start:end],
            sel_cols[start:end],
            patch_px=patch_px,
            relief_scale_m=1.0,
            variant="depth",
            bathy_pad=bathy_pad,
            bs_pad=bs_pad,
            valid_pad=valid_pad,
        )
        # Since each patch has zero mean over its valid pixels, global mean of local relief is 0.
        vals = patches[:, 0][masks[:, 0]].astype(np.float64)
        sum_sq += float(np.sum(vals * vals))
        total_valid += int(vals.size)

    if total_valid == 0:
        raise ValueError("No valid pixels found when computing relief_scale_m.")
    std = float(np.sqrt(sum_sq / float(total_valid)))
    return max(std, _MIN_RELIEF_SCALE)
