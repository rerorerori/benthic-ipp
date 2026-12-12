"""Tile-center index generation and per-split class summaries (no tiles written to disk).

Implements docs/specs/01-data.md §4.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benthic.data.labels import DISK_NODATA
from benthic.data.split import assign_spatial_blocks


def _window_valid_counts(valid_mask: np.ndarray, patch_px: int) -> np.ndarray:
    """Compute exact valid pixel counts for every ``patch_px x patch_px`` top-left window."""
    height, width = valid_mask.shape
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    integral[1:, 1:] = np.cumsum(np.cumsum(valid_mask.astype(np.int64), axis=0), axis=1)
    return (
        integral[patch_px:, patch_px:]
        - integral[:-patch_px, patch_px:]
        - integral[patch_px:, :-patch_px]
        + integral[:-patch_px, :-patch_px]
    )


def generate_tiles(
    valid: np.ndarray,
    label: np.ndarray,
    role: str,
    res_m: float = 5.0,
    patch_px: int = 32,
    stride_px: int = 16,
    min_valid_frac: float = 0.9,
    block_m: float = 1000.0,
    split_ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
    out_csv_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate tile center table ``(row, col, split, label)`` with zero cross-split leakage.

    Args:
        valid: 2D uint8 validity mask (1=valid, 0=invalid).
        label: 2D uint8 disk label array (classes 0..K-1, nodata=255).
        role: ``"dev"`` (spatial split), ``"test"``, or ``"extra"`` (all ``"test"``).
        res_m: Grid resolution in meters.
        patch_px: Square patch width/height in pixels.
        stride_px: Candidate center step in pixels.
        min_valid_frac: Minimum fraction of valid pixels inside each patch (e.g. 0.9).
        block_m: Spatial block side length in meters for dev split.
        split_ratios: ``(train, val, test)`` block split ratios.
        seed: Random seed for spatial block assignment.
        out_csv_path: Optional CSV path to write ``tiles_<block>.csv``.

    Returns:
        DataFrame with columns ``["row", "col", "split", "label"]``.
    """
    if role not in ("dev", "test", "extra"):
        raise ValueError(f"role must be 'dev', 'test', or 'extra', got {role!r}.")
    if valid.shape != label.shape or valid.ndim != 2:
        raise ValueError(f"Shape mismatch: valid={valid.shape}, label={label.shape}.")
    if patch_px < 1 or stride_px < 1:
        raise ValueError("patch_px and stride_px must be >= 1.")

    height, width = valid.shape
    half = patch_px // 2
    if height < patch_px or width < patch_px:
        empty_df = pd.DataFrame(columns=["row", "col", "split", "label"])
        if out_csv_path is not None:
            Path(out_csv_path).parent.mkdir(parents=True, exist_ok=True)
            empty_df.to_csv(out_csv_path, index=False)
        return empty_df

    valid_bool = (valid == 1) & (label != DISK_NODATA)
    win_counts = _window_valid_counts(valid_bool, patch_px=patch_px)
    min_valid_pixels = int(np.ceil(min_valid_frac * patch_px * patch_px - 1e-12))

    r0_candidates = np.arange(0, height - patch_px + 1, stride_px, dtype=np.int64)
    c0_candidates = np.arange(0, width - patch_px + 1, stride_px, dtype=np.int64)
    r0_grid, c0_grid = np.meshgrid(r0_candidates, c0_candidates, indexing="ij")
    r0_flat = r0_grid.ravel()
    c0_flat = c0_grid.ravel()

    row_centers = r0_flat + half
    col_centers = c0_flat + half

    keep = (
        valid_bool[row_centers, col_centers]
        & (win_counts[r0_flat, c0_flat] >= min_valid_pixels)
    )

    r0_kept = r0_flat[keep]
    c0_kept = c0_flat[keep]
    rows_kept = row_centers[keep]
    cols_kept = col_centers[keep]

    if role == "dev":
        block_px = int(round(block_m / res_m))
        if block_px < patch_px:
            raise ValueError(
                f"block_px ({block_px}) must be >= patch_px ({patch_px})."
            )
        r1_last = r0_kept + patch_px - 1
        c1_last = c0_kept + patch_px - 1
        br0 = r0_kept // block_px
        br1 = r1_last // block_px
        bc0 = c0_kept // block_px
        bc1 = c1_last // block_px
        inside_single_block = (br0 == br1) & (bc0 == bc1)

        rows_kept = rows_kept[inside_single_block]
        cols_kept = cols_kept[inside_single_block]
        block_pairs = list(
            zip(br0[inside_single_block].tolist(), bc0[inside_single_block].tolist(), strict=True)
        )
        block_to_split = assign_spatial_blocks(
            block_pairs,
            ratios=split_ratios,
            seed=seed,
        )
        splits = [block_to_split[bp] for bp in block_pairs]
    else:
        splits = ["test"] * int(rows_kept.size)

    labels_kept = label[rows_kept, cols_kept].astype(np.int64)
    df = pd.DataFrame(
        {
            "row": rows_kept.astype(np.int64),
            "col": cols_kept.astype(np.int64),
            "split": splits,
            "label": labels_kept,
        }
    )

    if out_csv_path is not None:
        out_p = Path(out_csv_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_p, index=False)

    return df


def summarize_tiles(tiles_df: pd.DataFrame, num_classes: int = 3) -> dict[str, Any]:
    """Summarize tile counts and per-class percentages for each split."""
    summary: dict[str, Any] = {"total_tiles": int(len(tiles_df)), "splits": {}}
    for split_name in ("train", "val", "test"):
        sub = tiles_df[tiles_df["split"] == split_name]
        if len(sub) == 0:
            continue
        counts = {
            cls_id: int(np.sum(sub["label"].to_numpy() == cls_id))
            for cls_id in range(num_classes)
        }
        pcts = {
            cls_id: round(100.0 * cnt / len(sub), 2)
            for cls_id, cnt in counts.items()
        }
        summary["splits"][split_name] = {
            "count": int(len(sub)),
            "class_counts": counts,
            "class_pct": pcts,
        }
    return summary
