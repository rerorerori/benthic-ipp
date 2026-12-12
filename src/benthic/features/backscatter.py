"""Vectorized multi-scale acoustic backscatter feature extraction.

Computes raw backscatter and per-scale circular-disk local mean, population standard
deviation, and exact NaN-aware median without Python pixel loops.

# docs/specs/02-features.md, Sec. 3-4
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import fftconvolve

from benthic.features.terrain import DEFAULT_MIN_VALID_FRAC, make_disk_footprint

DEFAULT_MEDIAN_BORDER_CHUNK_PX: int = 50_000


def _circular_mean_and_std(
    values: np.ndarray,
    valid: np.ndarray,
    radius_px: int,
    *,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute circular-disk local mean, population std, and exact valid counts via FFT.

    Shifts values by the global valid mean prior to squaring to prevent catastrophic
    cancellation on large constant offsets.
    """
    footprint = make_disk_footprint(radius_px)
    disk_size = int(np.sum(footprint))
    kernel = footprint.astype(np.float64)

    v = np.asarray(valid, dtype=bool) & np.isfinite(values)
    vals = np.asarray(values, dtype=np.float64)

    if not np.any(v):
        empty = np.full(vals.shape, np.nan, dtype=np.float64)
        return empty, empty.copy(), np.zeros(vals.shape, dtype=np.int64)

    global_mean = float(np.mean(vals[v]))
    shifted = np.where(v, vals - global_mean, 0.0)

    sum_x = fftconvolve(shifted, kernel, mode="same")
    sum_x2 = fftconvolve(shifted * shifted, kernel, mode="same")
    win_count = np.maximum(
        np.rint(fftconvolve(v.astype(np.float64), kernel, mode="same")).astype(np.int64),
        0,
    )

    ok = v & ((win_count / float(disk_size)) >= min_valid_frac) & (win_count > 0)
    safe_n = np.where(ok, win_count.astype(np.float64), 1.0)
    mean_shifted = sum_x / safe_n
    var = np.maximum((sum_x2 / safe_n) - (mean_shifted * mean_shifted), 0.0)

    local_mean = np.where(ok, mean_shifted + global_mean, np.nan)
    local_std = np.where(ok, np.sqrt(var), np.nan)
    return local_mean, local_std, win_count


def _circular_nan_median(
    values: np.ndarray,
    valid: np.ndarray,
    win_count: np.ndarray,
    radius_px: int,
    *,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
    border_chunk_px: int = DEFAULT_MEDIAN_BORDER_CHUNK_PX,
) -> np.ndarray:
    """Compute exact NaN-aware circular-disk median using C ``median_filter`` + border fix.

    Strategy:
        1. Interior pixels with ``win_count == disk_size`` have zero invalid neighbors,
           so C ``scipy.ndimage.median_filter`` produces the exact median.
        2. Boundary pixels with ``min_valid_frac <= win_count / disk_size < 1.0`` are
           computed with vectorized chunked ``np.nanmedian`` over their exact valid
           circular neighborhoods.
        3. Pixels with ``win_count / disk_size < min_valid_frac`` or invalid center get NaN.
    """
    if border_chunk_px < 1:
        raise ValueError(f"border_chunk_px must be >= 1, got {border_chunk_px}.")

    footprint = make_disk_footprint(radius_px)
    disk_size = int(np.sum(footprint))
    v = np.asarray(valid, dtype=bool) & np.isfinite(values)
    vals = np.asarray(values, dtype=np.float64)

    out = np.full(vals.shape, np.nan, dtype=np.float64)
    ok = v & ((win_count / float(disk_size)) >= min_valid_frac) & (win_count > 0)
    if not np.any(ok):
        return out

    full_interior = ok & (win_count == disk_size)
    if np.any(full_interior):
        # Compute median_filter on tight bounding box of full_interior padded by radius_px
        int_rows, int_cols = np.nonzero(full_interior)
        r0 = max(0, int(int_rows.min()) - radius_px)
        r1 = min(vals.shape[0], int(int_rows.max()) + radius_px + 1)
        c0 = max(0, int(int_cols.min()) - radius_px)
        c1 = min(vals.shape[1], int(int_cols.max()) + radius_px + 1)

        sub_vals = np.where(v[r0:r1, c0:c1], vals[r0:r1, c0:c1], 0.0)
        sub_med = median_filter(sub_vals, footprint=footprint, mode="constant", cval=0.0)
        sub_mask = full_interior[r0:r1, c0:c1]
        out[r0:r1, c0:c1][sub_mask] = sub_med[sub_mask]

    border = ok & (~full_interior)
    if np.any(border):
        b_rows, b_cols = np.nonzero(border)
        padded = np.pad(
            np.where(v, vals, np.nan),
            pad_width=radius_px,
            mode="constant",
            constant_values=np.nan,
        )
        dr, dc = np.nonzero(footprint)  # offsets in [0, 2*radius_px] matching padded coords
        n_border = b_rows.size
        for start in range(0, n_border, border_chunk_px):
            end = min(start + border_chunk_px, n_border)
            rr = b_rows[start:end]
            cc = b_cols[start:end]
            windows = padded[rr[:, None] + dr[None, :], cc[:, None] + dc[None, :]]
            out[rr, cc] = np.nanmedian(windows, axis=1)

    return out


def compute_backscatter_features(
    backscatter: np.ndarray,
    valid: np.ndarray,
    radii_px: Sequence[int],
    *,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
    border_chunk_px: int = DEFAULT_MEDIAN_BORDER_CHUNK_PX,
) -> dict[str, np.ndarray]:
    """Compute backscatter value plus per-scale local mean, std, and median."""
    if not (0.0 < min_valid_frac <= 1.0):
        raise ValueError(f"min_valid_frac must lie in (0, 1], got {min_valid_frac}.")

    bs = np.asarray(backscatter, dtype=np.float64)
    v = np.asarray(valid, dtype=bool) & np.isfinite(bs)

    out: dict[str, np.ndarray] = {"bs": np.where(v, bs, np.nan)}
    for r in radii_px:
        rad = int(r)
        mean_arr, std_arr, win_count = _circular_mean_and_std(
            bs, v, radius_px=rad, min_valid_frac=min_valid_frac
        )
        med_arr = _circular_nan_median(
            bs,
            v,
            win_count=win_count,
            radius_px=rad,
            min_valid_frac=min_valid_frac,
            border_chunk_px=border_chunk_px,
        )
        out[f"bs_mean_r{rad}"] = mean_arr
        out[f"bs_std_r{rad}"] = std_arr
        out[f"bs_median_r{rad}"] = med_arr
    return out
