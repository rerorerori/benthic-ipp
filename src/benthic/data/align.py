"""Raster inspection, CRS transform auditing, target-grid alignment, and preview rendering.

Implements docs/specs/01-data.md §3.3 and T1.8 preview figures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from pyproj import CRS as PyprojCRS
from pyproj.transformer import TransformerGroup
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject, transform_bounds

GRID_SNAP_EPS: float = 1e-9
PREVIEW_MAX_SIDE: int = 1100
PREVIEW_DPI: int = 120


@dataclass(frozen=True)
class TargetGrid:
    """Common metric target grid snapped to integer multiples of ``res_m``."""

    crs: CRS
    res_m: float
    bounds: tuple[float, float, float, float]  # (left, bottom, right, top)
    width: int
    height: int
    transform: Affine

    def to_dict(self) -> dict[str, Any]:
        """Serialize target grid metadata for ``meta.json``."""
        epsg = self.crs.to_epsg()
        return {
            "crs": f"EPSG:{epsg}" if epsg is not None else self.crs.to_string(),
            "res_m": float(self.res_m),
            "bounds": [float(v) for v in self.bounds],
            "width": int(self.width),
            "height": int(self.height),
            "transform": [float(v) for v in self.transform[:6]],
        }


def inspect_raster(path: str | Path) -> dict[str, Any]:
    """Read actual CRS, dtype, nodata, shape, bounds, and value range using windowed I/O."""
    raster_path = Path(path)
    with rasterio.open(raster_path) as src:
        nodata = src.nodata
        min_val = math.inf
        max_val = -math.inf
        valid_count = 0

        for _idx, window in src.block_windows(1):
            block = src.read(1, window=window)
            mask = np.ones(block.shape, dtype=bool)
            if np.issubdtype(block.dtype, np.floating):
                mask &= np.isfinite(block)
            if nodata is not None:
                if isinstance(nodata, float) and math.isnan(nodata):
                    mask &= ~np.isnan(block)
                else:
                    mask &= block != nodata
            if np.any(mask):
                vals = block[mask]
                valid_count += int(vals.size)
                bmin = float(np.min(vals))
                bmax = float(np.max(vals))
                if bmin < min_val:
                    min_val = bmin
                if bmax > max_val:
                    max_val = bmax

        epsg = src.crs.to_epsg() if src.crs is not None else None
        return {
            "path": str(raster_path),
            "filename": raster_path.name,
            "crs": src.crs.to_string() if src.crs is not None else None,
            "epsg": epsg,
            "crs_wkt_name": PyprojCRS.from_wkt(src.crs.to_wkt()).name if src.crs else None,
            "dtype": str(src.dtypes[0]),
            "nodata": None if nodata is None else (
                "NaN" if isinstance(nodata, float) and math.isnan(nodata) else float(nodata)
            ),
            "width": int(src.width),
            "height": int(src.height),
            "res": [float(src.res[0]), float(src.res[1])],
            "bounds": [float(v) for v in src.bounds],
            "valid_pixels": valid_count,
            "min": None if valid_count == 0 else min_val,
            "max": None if valid_count == 0 else max_val,
        }


def describe_crs_transform(
    src_crs: CRS | str,
    dst_crs: CRS | str,
) -> dict[str, Any]:
    """Inspect the exact PROJ transformation used between ``src_crs`` and ``dst_crs``."""
    p_src = PyprojCRS.from_user_input(src_crs.to_wkt() if isinstance(src_crs, CRS) else src_crs)
    p_dst = PyprojCRS.from_user_input(dst_crs.to_wkt() if isinstance(dst_crs, CRS) else dst_crs)

    if p_src == p_dst:
        return {
            "src_crs": p_src.name,
            "dst_crs": p_dst.name,
            "is_identity": True,
            "is_ballpark": False,
            "description": "Identity (CRS identical)",
            "definition": "noop",
            "accuracy_m": 0.0,
            "best_available": True,
        }

    tg = TransformerGroup(p_src, p_dst, always_xy=True)
    best = tg.transformers[0]
    desc = str(best.description)
    acc = best.accuracy
    is_ballpark = ("ballpark" in desc.lower()) or (acc is None) or (acc < 0)
    return {
        "src_crs": p_src.name,
        "dst_crs": p_dst.name,
        "is_identity": False,
        "is_ballpark": bool(is_ballpark),
        "description": desc,
        "definition": str(best.definition),
        "accuracy_m": None if acc is None else float(acc),
        "best_available": bool(tg.best_available),
    }


def compute_target_grid(
    raster_paths: list[str | Path],
    target_crs: str | CRS = "EPSG:32610",
    res_m: float = 5.0,
) -> TargetGrid:
    """Compute the inward-snapped intersection grid of ``raster_paths`` in ``target_crs``."""
    if not raster_paths:
        raise ValueError("raster_paths must contain at least one raster.")
    if res_m <= 0.0:
        raise ValueError(f"res_m must be > 0, got {res_m}.")

    dst_crs = CRS.from_user_input(target_crs)
    projected_bounds: list[tuple[float, float, float, float]] = []
    for p in raster_paths:
        with rasterio.open(p) as src:
            if src.crs is None:
                raise ValueError(f"Input raster {p} has no CRS.")
            b = transform_bounds(src.crs, dst_crs, *src.bounds, densify_pts=21)
            projected_bounds.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))

    inter_left = max(b[0] for b in projected_bounds)
    inter_bottom = max(b[1] for b in projected_bounds)
    inter_right = min(b[2] for b in projected_bounds)
    inter_top = min(b[3] for b in projected_bounds)

    left = math.ceil(inter_left / res_m - GRID_SNAP_EPS) * res_m
    bottom = math.ceil(inter_bottom / res_m - GRID_SNAP_EPS) * res_m
    right = math.floor(inter_right / res_m + GRID_SNAP_EPS) * res_m
    top = math.floor(inter_top / res_m + GRID_SNAP_EPS) * res_m

    if right <= left or top <= bottom:
        raise ValueError(
            f"Empty intersection after snapping to {res_m} m grid: "
            f"raw=({inter_left}, {inter_bottom}, {inter_right}, {inter_top})."
        )

    width = int(round((right - left) / res_m))
    height = int(round((top - bottom) / res_m))
    transform = from_origin(left, top, res_m, res_m)
    return TargetGrid(
        crs=dst_crs,
        res_m=float(res_m),
        bounds=(float(left), float(bottom), float(right), float(top)),
        width=width,
        height=height,
        transform=transform,
    )


def reproject_to_grid(
    src_path: str | Path | None,
    grid: TargetGrid,
    resampling: Resampling,
    dst_dtype: np.dtype | type,
    dst_nodata: float | int,
    *,
    src_array: np.ndarray | None = None,
    src_profile: dict[str, Any] | None = None,
) -> np.ndarray:
    """Reproject a single-band raster (from path or in-memory array) onto ``grid``."""
    dst = np.full((grid.height, grid.width), dst_nodata, dtype=dst_dtype)

    if src_array is not None:
        if src_profile is None:
            raise ValueError("src_profile is required when src_array is provided.")
        reproject(
            source=src_array,
            destination=dst,
            src_transform=src_profile["transform"],
            src_crs=src_profile["crs"],
            src_nodata=src_profile.get("nodata"),
            dst_transform=grid.transform,
            dst_crs=grid.crs,
            dst_nodata=dst_nodata,
            resampling=resampling,
        )
        return dst

    if src_path is None:
        raise ValueError("Either src_path or src_array must be provided.")

    with rasterio.open(src_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=grid.transform,
            dst_crs=grid.crs,
            dst_nodata=dst_nodata,
            resampling=resampling,
        )
    return dst


def write_geotiff(
    path: str | Path,
    array: np.ndarray,
    grid: TargetGrid,
    nodata: float | int | None,
) -> Path:
    """Write a single-band LZW-compressed GeoTIFF aligned to ``grid``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": 1,
        "dtype": array.dtype,
        "crs": grid.crs,
        "transform": grid.transform,
        "nodata": nodata,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(array, 1)
    return out_path


def render_block_preview(
    bathy: np.ndarray,
    bs: np.ndarray,
    label: np.ndarray,
    bs_source: np.ndarray,
    sensor_names: list[str],
    block_title: str,
    out_png_path: str | Path,
) -> Path:
    """Render 4-panel preview (bathy hillshade | backscatter | label | bs_source) < 1 MB."""
    h, w = bathy.shape
    step = max(1, math.ceil(max(h, w) / PREVIEW_MAX_SIDE))

    bathy_sub = bathy[::step, ::step]
    bs_sub = bs[::step, ::step]
    lbl_sub = label[::step, ::step]
    src_sub = bs_source[::step, ::step]

    fig = Figure(figsize=(14.0, 4.2), dpi=PREVIEW_DPI)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 4)

    # 1) Bathymetry hillshade
    bathy_valid = np.isfinite(bathy_sub)
    if np.any(bathy_valid):
        fill_val = float(np.nanmedian(bathy_sub))
        bathy_filled = np.where(bathy_valid, bathy_sub, fill_val)
        ls = LightSource(azdeg=315, altdeg=45)
        shaded = ls.shade(
            bathy_filled,
            cmap=ListedColormap(
                [
                    "#081d58", "#253494", "#225ea8", "#1d91c0",
                    "#41b6c4", "#7fcdbb", "#c7e9b4", "#edf8b1",
                ]
            ),
            vert_exag=3.0,
            blend_mode="soft",
            dx=5.0 * step,
            dy=5.0 * step,
        )
        shaded[~bathy_valid] = [0.92, 0.92, 0.92, 1.0]
        axes[0].imshow(shaded, interpolation="nearest")
        dmin = float(np.nanmin(bathy_sub))
        dmax = float(np.nanmax(bathy_sub))
        axes[0].set_title(f"Bathymetry ({dmin:.0f} to {dmax:.0f} m)")
    else:
        axes[0].set_title("Bathymetry (no data)")

    # 2) Backscatter (robust normalized, clipped [-3, 3])
    bs_cmap = ListedColormap(
        [f"#{v:02x}{v:02x}{v:02x}" for v in range(256)]
    )
    bs_cmap.set_bad(color="#ebebeb")
    axes[1].imshow(
        np.ma.masked_invalid(bs_sub),
        cmap=bs_cmap,
        vmin=-3.0,
        vmax=3.0,
        interpolation="nearest",
    )
    axes[1].set_title("Backscatter (robust norm)")

    # 3) SeafloorCharacter 3-class label
    lbl_cmap = ListedColormap(["#e6d598", "#5ea3a3", "#b84a39"])
    lbl_cmap.set_bad(color="#ebebeb")
    lbl_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], lbl_cmap.N)
    axes[2].imshow(
        np.ma.masked_where(lbl_sub == 255, lbl_sub),
        cmap=lbl_cmap,
        norm=lbl_norm,
        interpolation="nearest",
    )
    axes[2].set_title("SeafloorCharacter (3-class)")
    axes[2].legend(
        handles=[
            Patch(facecolor="#e6d598", label="0: smooth_low_bs"),
            Patch(facecolor="#5ea3a3", label="1: smooth_high_bs"),
            Patch(facecolor="#b84a39", label="2: rugose"),
        ],
        loc="lower right",
        fontsize=6.5,
        framealpha=0.85,
    )

    # 4) Backscatter sensor source
    n_sensors = max(1, len(sensor_names))
    palette = ["#2563eb", "#f59e0b", "#10b981", "#8b5cf6", "#ef4444"][:n_sensors]
    src_cmap = ListedColormap(palette)
    src_cmap.set_bad(color="#ebebeb")
    src_norm = BoundaryNorm(np.arange(n_sensors + 1) - 0.5, src_cmap.N)
    axes[3].imshow(
        np.ma.masked_where(src_sub == 255, src_sub),
        cmap=src_cmap,
        norm=src_norm,
        interpolation="nearest",
    )
    axes[3].set_title("Backscatter Source (bs_source)")
    axes[3].legend(
        handles=[
            Patch(facecolor=palette[i], label=f"{i}: {name}")
            for i, name in enumerate(sensor_names)
        ],
        loc="lower right",
        fontsize=6.5,
        framealpha=0.85,
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(block_title, fontsize=11, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    out_path = Path(out_png_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=PREVIEW_DPI)
    return out_path
