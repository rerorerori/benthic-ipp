"""Independent video observation processing and SeafloorCharacter confusion matrix.

Implements docs/specs/01-data.md §3.4 (video_obs).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyogrio
import pyogrio.raw
import shapely
from pyproj import CRS as PyprojCRS
from pyproj import Transformer
from rasterio.transform import rowcol

from benthic.data.align import TargetGrid
from benthic.data.labels import DISK_NODATA, MEMORY_IGNORE_INDEX


def process_video_observations(
    shp_path: str | Path,
    grid: TargetGrid,
    label_array: np.ndarray,
    valid_array: np.ndarray,
    label_map: dict[str, Any],
    out_csv_path: str | Path | None = None,
    num_classes: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read video point shapefile, reproject, clip to block, sample 5 m labels, and score.

    Args:
        shp_path: Path to USGS video observations point shapefile (``.shp``).
        grid: Aligned 5 m target grid.
        label_array: Aligned uint8 5 m SeafloorCharacter label array (nodata=255).
        valid_array: Aligned uint8 5 m valid mask (1=valid, 0=invalid).
        label_map: Parsed ``configs/label_map.yaml`` dict.
        out_csv_path: Optional output CSV path (``data/processed/<block>/video_obs.csv``).
        num_classes: Number of habitat classes (default 3).

    Returns:
        Tuple of ``(clipped_dataframe, summary_dict)``.
    """
    path = Path(shp_path)
    info = pyogrio.read_info(str(path))
    src_crs_raw = info.get("crs") or "EPSG:4326"
    src_crs = PyprojCRS.from_user_input(src_crs_raw)
    dst_crs = PyprojCRS.from_wkt(grid.crs.to_wkt())

    meta, _fids, geom_wkb, field_data = pyogrio.raw.read(str(path), read_geometry=True)
    field_names = [str(f) for f in meta["fields"]]
    lower_to_idx = {name.lower(): idx for idx, name in enumerate(field_names)}
    if "major_geo" not in lower_to_idx:
        raise ValueError(
            f"Video shapefile {path} missing MAJOR_GEO column; found {field_names}."
        )
    major_geo_raw = field_data[lower_to_idx["major_geo"]]

    geoms = shapely.from_wkb(geom_wkb)
    valid_geom_mask = np.array(
        [g is not None and not g.is_empty for g in geoms], dtype=bool
    )
    if not np.all(valid_geom_mask):
        geoms = geoms[valid_geom_mask]
        major_geo_raw = major_geo_raw[valid_geom_mask]

    coords = shapely.get_coordinates(geoms, include_z=False)
    transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)

    left, bottom, right, top = grid.bounds
    in_bounds = (xs >= left) & (xs < right) & (ys >= bottom) & (ys < top)

    major_geo_all = [
        "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
        for v in major_geo_raw
    ]
    all_major_geo_counts = dict(Counter(major_geo_all).most_common())

    xs_clip = xs[in_bounds]
    ys_clip = ys[in_bounds]
    major_geo_clip = [m for m, keep in zip(major_geo_all, in_bounds, strict=True) if keep]
    clipped_major_geo_counts = dict(Counter(major_geo_clip).most_common())

    geo_to_class: dict[str, int] = {
        str(k).strip().lower(): int(v)
        for k, v in label_map["video_major_geo_to_class"].items()
    }
    video_classes = np.array(
        [geo_to_class.get(val.lower(), MEMORY_IGNORE_INDEX) for val in major_geo_clip],
        dtype=np.int64,
    )
    unmapped_counts = {
        k: v for k, v in clipped_major_geo_counts.items() if k.lower() not in geo_to_class
    }

    if len(xs_clip) > 0:
        rows_arr, cols_arr = rowcol(grid.transform, xs_clip, ys_clip)
        rows_arr = np.asarray(rows_arr, dtype=np.int64)
        cols_arr = np.asarray(cols_arr, dtype=np.int64)
        in_shape = (
            (rows_arr >= 0)
            & (rows_arr < grid.height)
            & (cols_arr >= 0)
            & (cols_arr < grid.width)
        )
        rows_safe = np.clip(rows_arr, 0, grid.height - 1)
        cols_safe = np.clip(cols_arr, 0, grid.width - 1)

        raw_sc = label_array[rows_safe, cols_safe]
        sc_classes = np.where(
            in_shape & (raw_sc != DISK_NODATA),
            raw_sc.astype(np.int64),
            MEMORY_IGNORE_INDEX,
        )
        valid_flags = np.where(
            in_shape & (valid_array[rows_safe, cols_safe] == 1),
            1,
            0,
        ).astype(np.int64)
    else:
        sc_classes = np.empty(0, dtype=np.int64)
        valid_flags = np.empty(0, dtype=np.int64)

    df = pd.DataFrame(
        {
            "x": xs_clip,
            "y": ys_clip,
            "major_geo": major_geo_clip,
            "video_class": video_classes,
            "sc_class": sc_classes,
            "valid": valid_flags,
        }
    )

    if out_csv_path is not None:
        out_p = Path(out_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)

    # Confusion matrix: rows = video_class (0..K-1), cols = sc_class (0..K-1)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    paired_mask = (video_classes >= 0) & (sc_classes >= 0)
    for vc, sc in zip(video_classes[paired_mask], sc_classes[paired_mask], strict=True):
        if vc < num_classes and sc < num_classes:
            cm[vc, sc] += 1

    paired_total = int(np.sum(cm))
    overall_agreement_pct = (
        round(100.0 * float(np.trace(cm)) / paired_total, 2) if paired_total > 0 else 0.0
    )

    paired_valid_mask = paired_mask & (valid_flags == 1)
    cm_valid = np.zeros((num_classes, num_classes), dtype=np.int64)
    for vc, sc in zip(
        video_classes[paired_valid_mask], sc_classes[paired_valid_mask], strict=True
    ):
        if vc < num_classes and sc < num_classes:
            cm_valid[vc, sc] += 1
    paired_valid_total = int(np.sum(cm_valid))
    agreement_valid_pct = (
        round(100.0 * float(np.trace(cm_valid)) / paired_valid_total, 2)
        if paired_valid_total > 0
        else 0.0
    )

    summary = {
        "shapefile": str(path),
        "native_crs": src_crs.name,
        "total_points_in_shapefile": int(len(major_geo_all)),
        "points_in_block_bounds": int(len(df)),
        "points_on_valid_raster": int(np.sum(valid_flags == 1)),
        "points_paired_with_sc": paired_total,
        "points_paired_on_valid": paired_valid_total,
        "all_major_geo_counts": all_major_geo_counts,
        "block_major_geo_counts": clipped_major_geo_counts,
        "unmapped_major_geo_in_block": unmapped_counts,
        "confusion_matrix": cm.tolist(),
        "overall_agreement_pct": overall_agreement_pct,
        "confusion_matrix_valid_only": cm_valid.tolist(),
        "overall_agreement_valid_only_pct": agreement_valid_pct,
    }
    return df, summary
