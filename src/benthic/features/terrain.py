"""Vectorized multi-scale terrain (bathymetry) feature extraction.

Coordinate convention (standard north-up GeoTIFF, ``transform.e < 0``):
    - ``x`` increases eastwards along columns (``col + 1``).
    - ``y`` increases northwards along decreasing rows (``row - 1``).

References:
    - Horn, B.K.P. (1981), "Hill shading and the reflectance map",
      Proceedings of the IEEE, 69(1): 14-47.
    - Zevenbergen, L.W. & Thorne, C.R. (1987), "Quantitative analysis of land
      surface topography", Earth Surface Processes and Landforms, 12(1): 47-56.
    - Sappington, J.M., Longshore, K.M. & Thompson, D.B. (2007), "Quantifying
      landscape ruggedness for animal habitat analysis", J. Wildlife Management,
      71(5): 1419-1426 (Vector Ruggedness Measure, VRM).
    - Lundblad, E.R. et al. (2006), "A benthic terrain classification scheme for
      American Samoa", Marine Geodesy, 29(2): 89-111 (Bathymetric Position Index).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import fftconvolve

DEFAULT_MIN_VALID_FRAC: float = 0.5
DEFAULT_FLAT_GRAD_EPS: float = 1e-12


def make_disk_footprint(radius_px: int) -> np.ndarray:
    """Return a boolean 2D circular disk kernel with ``dx^2 + dy^2 <= radius_px^2``."""
    if radius_px < 1:
        raise ValueError(f"radius_px must be >= 1, got {radius_px}.")
    y, x = np.ogrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    return (x * x + y * y) <= (radius_px * radius_px)


def make_annulus_footprint(inner_radius_px: int, outer_radius_px: int) -> np.ndarray:
    """Return a boolean 2D circular annulus kernel with ``r_in^2 < dx^2 + dy^2 <= r_out^2``."""
    if inner_radius_px < 0 or outer_radius_px <= inner_radius_px:
        raise ValueError(
            f"Require 0 <= inner_radius_px < outer_radius_px, "
            f"got inner={inner_radius_px}, outer={outer_radius_px}."
        )
    y, x = np.ogrid[-outer_radius_px : outer_radius_px + 1, -outer_radius_px : outer_radius_px + 1]
    r2 = x * x + y * y
    return (r2 > (inner_radius_px * inner_radius_px)) & (r2 <= (outer_radius_px * outer_radius_px))


def _window_sum_and_count(
    values: np.ndarray,
    valid: np.ndarray,
    footprint: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact masked sums and integer valid counts over ``footprint`` via FFT."""
    kernel = footprint.astype(np.float64)
    v_mask = valid & np.isfinite(values)
    filled = np.where(v_mask, values, 0.0).astype(np.float64, copy=False)
    win_sum = fftconvolve(filled, kernel, mode="same")
    raw_count = fftconvolve(v_mask.astype(np.float64), kernel, mode="same")
    win_count = np.maximum(np.rint(raw_count).astype(np.int64), 0)
    return win_sum, win_count


def _extract_3x3_neighbors(
    arr: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return interior 3x3 stencil slices ``(z1..z9)`` in row-major north-to-south order.

    Layout around center ``z5 = arr[1:-1, 1:-1]``:
        z1 (NW)  z2 (N)  z3 (NE)
        z4 (W)   z5 (C)  z6 (E)
        z7 (SW)  z8 (S)  z9 (SE)
    """
    z1 = arr[:-2, :-2]
    z2 = arr[:-2, 1:-1]
    z3 = arr[:-2, 2:]
    z4 = arr[1:-1, :-2]
    z5 = arr[1:-1, 1:-1]
    z6 = arr[1:-1, 2:]
    z7 = arr[2:, :-2]
    z8 = arr[2:, 1:-1]
    z9 = arr[2:, 2:]
    return z1, z2, z3, z4, z5, z6, z7, z8, z9


def compute_horn_slope_aspect(
    bathy: np.ndarray,
    valid: np.ndarray,
    cell_m: float,
    *,
    flat_grad_eps: float = DEFAULT_FLAT_GRAD_EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Horn (1981) 3x3 slope (deg & rad) and downslope aspect sin/cos.

    Requires all 9 cells in the 3x3 stencil to be valid and finite to avoid
    artificial edge gradients across nodata boundaries. On flat terrain
    (``||grad z|| <= flat_grad_eps``), ``aspect_sin`` and ``aspect_cos`` are ``0.0``.

    Returns:
        ``(slope_deg, aspect_sin, aspect_cos, slope_rad)``, all float64 ``(H, W)``.

    # Horn 1981, Proceedings of the IEEE 69(1): 14-47
    """
    if cell_m <= 0.0:
        raise ValueError(f"cell_m must be positive, got {cell_m}.")

    z = np.asarray(bathy, dtype=np.float64)
    v = np.asarray(valid, dtype=bool) & np.isfinite(z)
    h, w = z.shape

    slope_deg = np.full((h, w), np.nan, dtype=np.float64)
    slope_rad = np.full((h, w), np.nan, dtype=np.float64)
    aspect_sin = np.full((h, w), np.nan, dtype=np.float64)
    aspect_cos = np.full((h, w), np.nan, dtype=np.float64)

    if h < 3 or w < 3:
        return slope_deg, aspect_sin, aspect_cos, slope_rad

    z1, z2, z3, z4, _z5, z6, z7, z8, z9 = _extract_3x3_neighbors(z)
    v1, v2, v3, v4, v5, v6, v7, v8, v9 = _extract_3x3_neighbors(v)
    stencil_valid = v1 & v2 & v3 & v4 & v5 & v6 & v7 & v8 & v9

    dz_dx = ((z3 + 2.0 * z6 + z9) - (z1 + 2.0 * z4 + z7)) / (8.0 * cell_m)
    dz_dy = ((z1 + 2.0 * z2 + z3) - (z7 + 2.0 * z8 + z9)) / (8.0 * cell_m)

    grad_norm = np.hypot(dz_dx, dz_dy)
    s_rad = np.arctan(grad_norm)
    s_deg = np.degrees(s_rad)

    non_flat = grad_norm > flat_grad_eps
    safe_norm = np.where(non_flat, grad_norm, 1.0)
    # Downslope direction vector in (East, North) is (-dz_dx, -dz_dy)
    a_sin = np.where(non_flat, -dz_dx / safe_norm, 0.0)
    a_cos = np.where(non_flat, -dz_dy / safe_norm, 0.0)

    slope_rad[1:-1, 1:-1] = np.where(stencil_valid, s_rad, np.nan)
    slope_deg[1:-1, 1:-1] = np.where(stencil_valid, s_deg, np.nan)
    aspect_sin[1:-1, 1:-1] = np.where(stencil_valid, a_sin, np.nan)
    aspect_cos[1:-1, 1:-1] = np.where(stencil_valid, a_cos, np.nan)
    return slope_deg, aspect_sin, aspect_cos, slope_rad


def compute_curvatures(
    bathy: np.ndarray,
    valid: np.ndarray,
    cell_m: float,
    *,
    flat_grad_eps: float = DEFAULT_FLAT_GRAD_EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Zevenbergen & Thorne (1987) plan and profile curvatures (1/m).

    Returns:
        ``(curv_plan, curv_profile)``, both float64 ``(H, W)``. On flat pixels
        (``G^2 + H^2 <= flat_grad_eps^2``), both curvatures are ``0.0``.

    # Zevenbergen & Thorne 1987, Earth Surface Processes and Landforms 12(1): 47-56
    """
    if cell_m <= 0.0:
        raise ValueError(f"cell_m must be positive, got {cell_m}.")

    z = np.asarray(bathy, dtype=np.float64)
    v = np.asarray(valid, dtype=bool) & np.isfinite(z)
    h, w = z.shape

    curv_plan = np.full((h, w), np.nan, dtype=np.float64)
    curv_profile = np.full((h, w), np.nan, dtype=np.float64)

    if h < 3 or w < 3:
        return curv_plan, curv_profile

    z1, z2, z3, z4, z5, z6, z7, z8, z9 = _extract_3x3_neighbors(z)
    v1, v2, v3, v4, v5, v6, v7, v8, v9 = _extract_3x3_neighbors(v)
    stencil_valid = v1 & v2 & v3 & v4 & v5 & v6 & v7 & v8 & v9

    cell_sq = cell_m * cell_m
    d_coef = ((z4 + z6) * 0.5 - z5) / cell_sq
    e_coef = ((z2 + z8) * 0.5 - z5) / cell_sq
    f_coef = (-z1 + z3 + z7 - z9) / (4.0 * cell_sq)
    g_coef = (z6 - z4) / (2.0 * cell_m)
    h_coef = (z2 - z8) / (2.0 * cell_m)

    p_sq = g_coef * g_coef + h_coef * h_coef
    non_flat = p_sq > (flat_grad_eps * flat_grad_eps)
    safe_p = np.where(non_flat, p_sq, 1.0)

    prof = np.where(
        non_flat,
        -2.0 * (d_coef * g_coef * g_coef + e_coef * h_coef * h_coef + f_coef * g_coef * h_coef)
        / safe_p,
        0.0,
    )
    plan = np.where(
        non_flat,
        2.0 * (d_coef * h_coef * h_coef + e_coef * g_coef * g_coef - f_coef * g_coef * h_coef)
        / safe_p,
        0.0,
    )

    curv_profile[1:-1, 1:-1] = np.where(stencil_valid, prof, np.nan)
    curv_plan[1:-1, 1:-1] = np.where(stencil_valid, plan, np.nan)
    return curv_plan, curv_profile


def compute_vrm(
    slope_rad: np.ndarray,
    aspect_sin: np.ndarray,
    aspect_cos: np.ndarray,
    valid: np.ndarray,
    radius_px: int,
    *,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
) -> np.ndarray:
    """Compute Vector Ruggedness Measure (VRM) over a circular disk of ``radius_px``.

    Unit normal vector at each valid pixel:
        ``nx = sin(slope) * sin(aspect)``,
        ``ny = sin(slope) * cos(aspect)``,
        ``nz = cos(slope)``.
    ``VRM = 1 - ||sum(n)|| / n_valid`` (clamped to ``[0, 1]``). Pixels whose
    window valid fraction is ``< min_valid_frac`` or whose center is invalid get ``NaN``.

    # Sappington et al. 2007, J. Wildlife Management 71(5): 1419-1426
    """
    if not (0.0 < min_valid_frac <= 1.0):
        raise ValueError(f"min_valid_frac must lie in (0, 1], got {min_valid_frac}.")

    s_rad = np.asarray(slope_rad, dtype=np.float64)
    a_sin = np.asarray(aspect_sin, dtype=np.float64)
    a_cos = np.asarray(aspect_cos, dtype=np.float64)
    normal_valid = (
        np.asarray(valid, dtype=bool)
        & np.isfinite(s_rad)
        & np.isfinite(a_sin)
        & np.isfinite(a_cos)
    )

    sin_s = np.where(normal_valid, np.sin(s_rad), 0.0)
    nz = np.where(normal_valid, np.cos(s_rad), 0.0)
    nx = np.where(normal_valid, sin_s * a_sin, 0.0)
    ny = np.where(normal_valid, sin_s * a_cos, 0.0)

    footprint = make_disk_footprint(radius_px)
    disk_size = int(np.sum(footprint))
    kernel = footprint.astype(np.float64)

    sx = fftconvolve(nx, kernel, mode="same")
    sy = fftconvolve(ny, kernel, mode="same")
    sz = fftconvolve(nz, kernel, mode="same")
    n_valid = np.maximum(
        np.rint(fftconvolve(normal_valid.astype(np.float64), kernel, mode="same")).astype(
            np.int64
        ),
        0,
    )

    ok = normal_valid & ((n_valid / float(disk_size)) >= min_valid_frac) & (n_valid > 0)
    safe_n = np.where(ok, n_valid.astype(np.float64), 1.0)
    resultant = np.sqrt(sx * sx + sy * sy + sz * sz)
    vrm = np.clip(1.0 - (resultant / safe_n), 0.0, 1.0)
    return np.where(ok, vrm, np.nan)


def compute_bpi(
    bathy: np.ndarray,
    valid: np.ndarray,
    inner_radius_px: int,
    outer_radius_px: int,
    *,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
) -> np.ndarray:
    """Compute Bathymetric Position Index (BPI = depth - circular annulus mean).

    Annulus footprint satisfies ``inner_radius_px^2 < dx^2 + dy^2 <= outer_radius_px^2``.
    Output is ``NaN`` when center is invalid or valid fraction in the annulus is
    ``< min_valid_frac``.

    # Lundblad et al. 2006, Marine Geodesy 29(2): 89-111
    """
    if not (0.0 < min_valid_frac <= 1.0):
        raise ValueError(f"min_valid_frac must lie in (0, 1], got {min_valid_frac}.")

    z = np.asarray(bathy, dtype=np.float64)
    v = np.asarray(valid, dtype=bool) & np.isfinite(z)

    footprint = make_annulus_footprint(inner_radius_px, outer_radius_px)
    ring_size = int(np.sum(footprint))
    win_sum, win_count = _window_sum_and_count(z, v, footprint)

    ok = v & ((win_count / float(ring_size)) >= min_valid_frac) & (win_count > 0)
    safe_n = np.where(ok, win_count.astype(np.float64), 1.0)
    ring_mean = win_sum / safe_n
    return np.where(ok, z - ring_mean, np.nan)


def compute_terrain_features(
    bathy: np.ndarray,
    valid: np.ndarray,
    cell_m: float,
    radii_px: Sequence[int],
    bpi_inner_radii_px: Sequence[int],
    *,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
    flat_grad_eps: float = DEFAULT_FLAT_GRAD_EPS,
) -> dict[str, np.ndarray]:
    """Compute all bathymetry-derived terrain features in canonical band order."""
    if len(radii_px) != len(bpi_inner_radii_px):
        raise ValueError(
            f"radii_px (len={len(radii_px)}) and bpi_inner_radii_px "
            f"(len={len(bpi_inner_radii_px)}) must have equal length."
        )

    z = np.asarray(bathy, dtype=np.float64)
    v = np.asarray(valid, dtype=bool) & np.isfinite(z)

    depth = np.where(v, z, np.nan)
    slope_deg, aspect_sin, aspect_cos, slope_rad = compute_horn_slope_aspect(
        z, v, cell_m=cell_m, flat_grad_eps=flat_grad_eps
    )
    curv_plan, curv_profile = compute_curvatures(
        z, v, cell_m=cell_m, flat_grad_eps=flat_grad_eps
    )

    out: dict[str, np.ndarray] = {
        "depth": depth,
        "slope_deg": slope_deg,
        "aspect_sin": aspect_sin,
        "aspect_cos": aspect_cos,
        "curv_plan": curv_plan,
        "curv_profile": curv_profile,
    }
    for r in radii_px:
        out[f"vrm_r{int(r)}"] = compute_vrm(
            slope_rad=slope_rad,
            aspect_sin=aspect_sin,
            aspect_cos=aspect_cos,
            valid=v,
            radius_px=int(r),
            min_valid_frac=min_valid_frac,
        )
    for r_in, r_out in zip(bpi_inner_radii_px, radii_px, strict=True):
        out[f"bpi_r{int(r_out)}"] = compute_bpi(
            bathy=z,
            valid=v,
            inner_radius_px=int(r_in),
            outer_radius_px=int(r_out),
            min_valid_frac=min_valid_frac,
        )
    return out
