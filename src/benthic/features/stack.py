"""Feature stacking, raster I/O, and metadata summarization for M2a.

Strictly consumes only ``bathy``, ``bs``, and ``valid`` inputs. Neither ``label.tif``
nor ``bs_source.tif`` is ever read or used as a feature.

# docs/specs/02-features.md
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from benthic.features.backscatter import (
    DEFAULT_MEDIAN_BORDER_CHUNK_PX,
    compute_backscatter_features,
)
from benthic.features.terrain import (
    DEFAULT_FLAT_GRAD_EPS,
    DEFAULT_MIN_VALID_FRAC,
    compute_terrain_features,
)

FEAT_VALID_NODATA: int = 0


@dataclass(frozen=True)
class FeatureStack:
    """In-memory multi-band feature raster and validity mask."""

    data: np.ndarray  # shape (C, H, W), float64
    band_names: tuple[str, ...]
    feat_valid: np.ndarray  # shape (H, W), bool
    cell_m: float
    radii_px: tuple[int, ...]
    bpi_inner_radii_px: tuple[int, ...]


def is_backscatter_band(band_name: str) -> bool:
    """Return ``True`` if ``band_name`` belongs to the backscatter feature group."""
    return band_name == "bs" or band_name.startswith("bs_")


def build_feature_stack(
    bathy: np.ndarray,
    backscatter: np.ndarray,
    valid: np.ndarray,
    cell_m: float,
    radii_px: Sequence[int] = (3, 9),
    bpi_inner_radii_px: Sequence[int] = (1, 3),
    *,
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
    flat_grad_eps: float = DEFAULT_FLAT_GRAD_EPS,
    border_chunk_px: int = DEFAULT_MEDIAN_BORDER_CHUNK_PX,
) -> FeatureStack:
    """Compute and stack all handcrafted terrain and backscatter features.

    ``feat_valid`` is ``True`` where ``valid`` is ``True`` and every feature band is finite.
    """
    bathy_arr = np.asarray(bathy, dtype=np.float64)
    bs_arr = np.asarray(backscatter, dtype=np.float64)
    valid_arr = np.asarray(valid, dtype=bool)
    if bathy_arr.ndim != 2 or bs_arr.shape != bathy_arr.shape or valid_arr.shape != bathy_arr.shape:
        raise ValueError(
            f"Shape mismatch: bathy={bathy_arr.shape}, bs={bs_arr.shape}, valid={valid_arr.shape}."
        )

    radii_tuple = tuple(int(r) for r in radii_px)
    inner_tuple = tuple(int(r) for r in bpi_inner_radii_px)

    terrain_bands = compute_terrain_features(
        bathy=bathy_arr,
        valid=valid_arr,
        cell_m=cell_m,
        radii_px=radii_tuple,
        bpi_inner_radii_px=inner_tuple,
        min_valid_frac=min_valid_frac,
        flat_grad_eps=flat_grad_eps,
    )
    bs_bands = compute_backscatter_features(
        backscatter=bs_arr,
        valid=valid_arr,
        radii_px=radii_tuple,
        min_valid_frac=min_valid_frac,
        border_chunk_px=border_chunk_px,
    )

    band_names = tuple(terrain_bands.keys()) + tuple(bs_bands.keys())
    arrays = [terrain_bands[n] for n in terrain_bands] + [bs_bands[n] for n in bs_bands]
    data = np.stack(arrays, axis=0)
    feat_valid = valid_arr & np.all(np.isfinite(data), axis=0)

    return FeatureStack(
        data=data,
        band_names=band_names,
        feat_valid=feat_valid,
        cell_m=float(cell_m),
        radii_px=radii_tuple,
        bpi_inner_radii_px=inner_tuple,
    )


def summarize_feature_stack(stack: FeatureStack) -> dict[str, Any]:
    """Compute per-band descriptive statistics over ``feat_valid`` pixels."""
    fv = stack.feat_valid
    n_feat_valid = int(np.sum(fv))
    band_stats: dict[str, dict[str, float | int | None]] = {}

    for idx, name in enumerate(stack.band_names):
        band = stack.data[idx]
        fin_mask = np.isfinite(band)
        vals = band[fv]
        if vals.size == 0:
            band_stats[name] = {
                "finite_pixels": int(np.sum(fin_mask)),
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
                "p05": None,
                "p50": None,
                "p95": None,
            }
        else:
            q05, q50, q95 = np.percentile(vals, [5.0, 50.0, 95.0])
            band_stats[name] = {
                "finite_pixels": int(np.sum(fin_mask)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "p05": float(q05),
                "p50": float(q50),
                "p95": float(q95),
            }

    return {
        "n_bands": len(stack.band_names),
        "band_names": list(stack.band_names),
        "bathymetry_bands": [n for n in stack.band_names if not is_backscatter_band(n)],
        "backscatter_bands": [n for n in stack.band_names if is_backscatter_band(n)],
        "cell_m": stack.cell_m,
        "radii_px": list(stack.radii_px),
        "radii_m": [float(r * stack.cell_m) for r in stack.radii_px],
        "bpi_inner_radii_px": list(stack.bpi_inner_radii_px),
        "height": int(stack.data.shape[1]),
        "width": int(stack.data.shape[2]),
        "feat_valid_pixels": n_feat_valid,
        "band_stats": band_stats,
    }


def build_and_write_block_features(
    block_dir: str | Path,
    *,
    radii_px: Sequence[int] = (3, 9),
    bpi_inner_radii_px: Sequence[int] = (1, 3),
    min_valid_frac: float = DEFAULT_MIN_VALID_FRAC,
    flat_grad_eps: float = DEFAULT_FLAT_GRAD_EPS,
    border_chunk_px: int = DEFAULT_MEDIAN_BORDER_CHUNK_PX,
    output_dtype: str = "float32",
    compression: str = "deflate",
) -> dict[str, Any]:
    """Read ``{bathy,bs,valid}.tif`` in ``block_dir`` and write feature outputs.

    Writes:
        - ``features.tif`` (multi-band GeoTIFF with band descriptions)
        - ``feat_valid.tif`` (uint8 validity mask: 1=valid, 0=invalid)
        - ``features_meta.json`` (band names, scales, statistics, runtime)
    """
    t0 = time.perf_counter()
    bdir = Path(block_dir)
    bathy_path = bdir / "bathy.tif"
    bs_path = bdir / "bs.tif"
    valid_path = bdir / "valid.tif"

    with rasterio.open(bathy_path) as ds_bathy:
        bathy = ds_bathy.read(1).astype(np.float64)
        profile = ds_bathy.profile.copy()
        res_x, res_y = ds_bathy.res
        if not np.isclose(res_x, res_y, rtol=1e-6):
            raise ValueError(f"Non-square pixels not supported: res=({res_x}, {res_y}).")
        cell_m = float(res_x)
        crs_str = str(ds_bathy.crs)

    with rasterio.open(bs_path) as ds_bs:
        bs = ds_bs.read(1).astype(np.float64)

    with rasterio.open(valid_path) as ds_valid:
        valid_u8 = ds_valid.read(1)
        valid = valid_u8 == 1

    stack = build_feature_stack(
        bathy=bathy,
        backscatter=bs,
        valid=valid,
        cell_m=cell_m,
        radii_px=radii_px,
        bpi_inner_radii_px=bpi_inner_radii_px,
        min_valid_frac=min_valid_frac,
        flat_grad_eps=flat_grad_eps,
        border_chunk_px=border_chunk_px,
    )

    out_np_dtype = np.dtype(output_dtype)
    use_tiled = stack.data.shape[1] >= 256 and stack.data.shape[2] >= 256
    base_profile = {
        k: v for k, v in profile.items() if k not in ("blockxsize", "blockysize", "tiled")
    }
    tile_kwargs: dict[str, Any] = (
        {"tiled": True, "blockxsize": 256, "blockysize": 256} if use_tiled else {"tiled": False}
    )

    feat_profile = base_profile.copy()
    feat_profile.update(
        driver="GTiff",
        count=len(stack.band_names),
        dtype=out_np_dtype.name,
        nodata=np.nan,
        compress=compression,
        **tile_kwargs,
    )
    features_path = bdir / "features.tif"
    with rasterio.open(features_path, "w", **feat_profile) as dst:
        for idx, name in enumerate(stack.band_names, start=1):
            dst.write(stack.data[idx - 1].astype(out_np_dtype, copy=False), idx)
            dst.set_band_description(idx, name)

    valid_profile = base_profile.copy()
    valid_profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=FEAT_VALID_NODATA,
        compress=compression,
        **tile_kwargs,
    )
    feat_valid_path = bdir / "feat_valid.tif"
    with rasterio.open(feat_valid_path, "w", **valid_profile) as dst_v:
        dst_v.write(stack.feat_valid.astype(np.uint8), 1)
        dst_v.set_band_description(1, "feat_valid")

    elapsed_s = time.perf_counter() - t0
    meta = summarize_feature_stack(stack)
    meta.update(
        {
            "block": bdir.name,
            "crs": crs_str,
            "input_valid_pixels": int(np.sum(valid)),
            "feat_valid_retention_pct": round(
                100.0 * meta["feat_valid_pixels"] / max(int(np.sum(valid)), 1), 4
            ),
            "min_valid_frac": float(min_valid_frac),
            "output_dtype": out_np_dtype.name,
            "compression": compression,
            "features_tif": str(features_path),
            "feat_valid_tif": str(feat_valid_path),
            "elapsed_s": round(elapsed_s, 3),
        }
    )

    meta_path = bdir / "features_meta.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return meta
