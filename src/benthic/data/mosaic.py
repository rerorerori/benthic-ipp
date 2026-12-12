"""Per-sensor robust backscatter normalization, priority mosaicking, and seam auditing.

Implements docs/specs/01-data.md §3.3 (backscatter mosaic).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.enums import Resampling

from benthic.data.align import TargetGrid, reproject_to_grid

BS_SOURCE_NODATA: int = 255


@dataclass
class MosaicResult:
    """Output of multi-sensor backscatter normalization and mosaicking."""

    mosaic: np.ndarray  # float32 (H, W), NaN nodata
    bs_source: np.ndarray  # uint8 (H, W), sensor index 0..M-1, 255 nodata
    norm_params: list[dict[str, Any]]  # ordered by priority_index 0..M-1
    normalized_layers: list[np.ndarray]  # per-sensor normalized arrays in priority order


def robust_normalize_layer(arr: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Normalize valid (finite) pixels with ``(x - median) / IQR``.

    Returns normalized float32 array (NaN preserved) and ``{median, q25, q75, iqr}``.
    """
    valid = np.isfinite(arr)
    if not np.any(valid):
        raise ValueError("Cannot normalize backscatter layer with zero valid pixels.")

    vals = arr[valid].astype(np.float64, copy=False)
    q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
    iqr = float(q75 - q25)
    if iqr <= 0.0:
        raise ValueError(
            f"Backscatter layer has non-positive IQR ({iqr}); cannot robust-normalize."
        )

    out = np.full(arr.shape, np.nan, dtype=np.float32)
    out[valid] = ((vals - float(med)) / iqr).astype(np.float32)
    return out, {
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": iqr,
    }


def build_backscatter_mosaic(
    sensor_entries: list[dict[str, Any]],
    grid: TargetGrid,
) -> MosaicResult:
    """Reproject, robust-normalize, prioritize by valid coverage, and mosaic backscatter files.

    Args:
        sensor_entries: List of dicts with keys ``path``, ``sensor``, and ``filename``.
        grid: Target metric grid (5 m EPSG:32610).

    Returns:
        ``MosaicResult`` with mosaic, ``bs_source``, per-sensor ``norm_params``,
        and individual normalized layers in priority order.
    """
    if not sensor_entries:
        raise ValueError("sensor_entries must not be empty.")

    staged: list[dict[str, Any]] = []
    for entry in sensor_entries:
        src_path = Path(entry["path"])
        raw_aligned = reproject_to_grid(
            src_path,
            grid=grid,
            resampling=Resampling.average,
            dst_dtype=np.float32,
            dst_nodata=np.nan,
        )
        valid_mask = np.isfinite(raw_aligned)
        valid_count = int(np.sum(valid_mask))
        norm_arr, stats = robust_normalize_layer(raw_aligned)
        staged.append(
            {
                "filename": str(entry.get("filename", src_path.name)),
                "sensor": str(entry.get("sensor", src_path.stem)),
                "path": str(src_path),
                "valid_pixels_in_target": valid_count,
                "norm_arr": norm_arr,
                "stats": stats,
            }
        )

    # Priority order: most valid pixels in target area first (filename tie-breaker).
    staged.sort(key=lambda item: (-item["valid_pixels_in_target"], item["filename"]))

    mosaic = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
    bs_source = np.full((grid.height, grid.width), BS_SOURCE_NODATA, dtype=np.uint8)
    norm_params: list[dict[str, Any]] = []
    normalized_layers: list[np.ndarray] = []

    for priority_idx, item in enumerate(staged):
        layer = item["norm_arr"]
        fill_mask = np.isnan(mosaic) & np.isfinite(layer)
        mosaic[fill_mask] = layer[fill_mask]
        bs_source[fill_mask] = np.uint8(priority_idx)
        normalized_layers.append(layer)

    total_mosaic_valid = int(np.sum(bs_source != BS_SOURCE_NODATA))
    for priority_idx, item in enumerate(staged):
        used_px = int(np.sum(bs_source == priority_idx))
        share_pct = (100.0 * used_px / total_mosaic_valid) if total_mosaic_valid > 0 else 0.0
        norm_params.append(
            {
                "priority_index": priority_idx,
                "sensor": item["sensor"],
                "filename": item["filename"],
                "valid_pixels_in_target": item["valid_pixels_in_target"],
                "mosaic_pixels_used": used_px,
                "mosaic_share_pct": round(share_pct, 4),
                **item["stats"],
            }
        )

    return MosaicResult(
        mosaic=mosaic,
        bs_source=bs_source,
        norm_params=norm_params,
        normalized_layers=normalized_layers,
    )


def compute_seam_label_stats(
    bs_source: np.ndarray,
    label: np.ndarray,
    valid: np.ndarray,
    num_classes: int = 3,
) -> dict[str, Any]:
    """Identify valid pixels adjacent (4-connected) to a different sensor and summarize labels."""
    valid_bool = valid == 1
    seam = np.zeros(bs_source.shape, dtype=bool)

    # Horizontal neighbors
    h_diff = (
        valid_bool[:, :-1]
        & valid_bool[:, 1:]
        & (bs_source[:, :-1] != bs_source[:, 1:])
    )
    seam[:, :-1] |= h_diff
    seam[:, 1:] |= h_diff

    # Vertical neighbors
    v_diff = (
        valid_bool[:-1, :]
        & valid_bool[1:, :]
        & (bs_source[:-1, :] != bs_source[1:, :])
    )
    seam[:-1, :] |= v_diff
    seam[1:, :] |= v_diff

    seam_count = int(np.sum(seam))
    class_counts: dict[int, int] = {}
    class_pct: dict[int, float] = {}
    if seam_count > 0:
        seam_labels = label[seam]
        for cls_id in range(num_classes):
            cnt = int(np.sum(seam_labels == cls_id))
            class_counts[cls_id] = cnt
            class_pct[cls_id] = round(100.0 * cnt / seam_count, 2)
    else:
        for cls_id in range(num_classes):
            class_counts[cls_id] = 0
            class_pct[cls_id] = 0.0

    return {
        "seam_pixel_count": seam_count,
        "class_counts": class_counts,
        "class_pct": class_pct,
    }
