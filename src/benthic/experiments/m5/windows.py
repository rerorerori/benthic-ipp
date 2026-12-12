"""Deterministic non-overlapping 1 km x 1 km mission window selection for M5.

# docs/specs/05-experiments.md §2
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol

from benthic.common.seed import make_rng
from benthic.ipp.world import DISK_LABEL_NODATA


def _boxes_overlap(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> bool:
    """Return True iff two axis-aligned pixel boxes ``(row0, col0, h, w)`` overlap."""
    r0a, c0a, ha, wa = a
    r0b, c0b, hb, wb = b
    return (r0a < r0b + hb) and (r0b < r0a + ha) and (c0a < c0b + wb) and (c0b < c0a + wa)


def select_windows_from_arrays(
    valid: np.ndarray,
    labels: np.ndarray,
    *,
    block_name: str,
    win_px: int = 200,
    stride_px: int = 100,
    min_valid_frac: float = 0.90,
    min_class_frac: float = 0.05,
    n_pilot: int = 0,
    n_eval: int = 10,
    n_classes: int = 3,
    seed: int = 42,
    video_rc: tuple[np.ndarray, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Select deterministic non-overlapping pilot and eval windows meeting validity/class rules."""
    h, w = valid.shape
    candidates: list[dict[str, Any]] = []
    win_area = float(win_px * win_px)

    for r0 in range(0, h - win_px + 1, stride_px):
        for c0 in range(0, w - win_px + 1, stride_px):
            v_sub = valid[r0 : r0 + win_px, c0 : c0 + win_px]
            n_valid = int(np.sum(v_sub))
            valid_frac = n_valid / win_area
            if valid_frac < min_valid_frac - 1e-12:
                continue
            y_sub = labels[r0 : r0 + win_px, c0 : c0 + win_px][v_sub]
            counts = np.bincount(y_sub.astype(np.int64), minlength=n_classes)
            props = counts.astype(np.float64) / float(n_valid)
            if np.any(props < min_class_frac - 1e-12):
                continue

            n_video = 0
            if video_rc is not None:
                vr, vc = video_rc
                in_win = (vr >= r0) & (vr < r0 + win_px) & (vc >= c0) & (vc < c0 + win_px)
                n_video = int(np.sum(in_win))

            candidates.append(
                {
                    "block": block_name,
                    "row0": int(r0),
                    "col0": int(c0),
                    "h": int(win_px),
                    "w": int(win_px),
                    "valid_frac": float(valid_frac),
                    "p0": float(props[0]),
                    "p1": float(props[1]),
                    "p2": float(props[2]),
                    "n_video": n_video,
                }
            )

    n_needed = n_pilot + n_eval
    if len(candidates) < n_needed:
        raise RuntimeError(
            f"Block {block_name!r} has only {len(candidates)} eligible windows, need {n_needed}."
        )

    rng = make_rng(seed)
    order = rng.permutation(len(candidates))

    selected: list[dict[str, Any]] = []
    selected_boxes: list[tuple[int, int, int, int]] = []
    for idx in order.tolist():
        cand = candidates[idx]
        box = (cand["row0"], cand["col0"], cand["h"], cand["w"])
        if any(_boxes_overlap(box, existing) for existing in selected_boxes):
            continue
        selected.append(cand)
        selected_boxes.append(box)
        if len(selected) == n_needed:
            break

    if len(selected) < n_needed:
        raise RuntimeError(
            f"Block {block_name!r} yielded only {len(selected)} non-overlapping windows "
            f"(need {n_needed})."
        )

    rows: list[dict[str, Any]] = []
    for i, item in enumerate(selected):
        role = "pilot" if i < n_pilot else "eval"
        local_idx = i if role == "pilot" else (i - n_pilot)
        prefix = "p" if role == "pilot" else "e"
        short_blk = (
            "hmb"
            if "half_moon" in block_name
            else ("bodega" if "bodega" in block_name else block_name)
        )
        rows.append(
            {
                "block": item["block"],
                "role": role,
                "window_id": f"{short_blk}_{prefix}{local_idx:02d}",
                "row0": item["row0"],
                "col0": item["col0"],
                "h": item["h"],
                "w": item["w"],
                "valid_frac": round(item["valid_frac"], 6),
                "p0": round(item["p0"], 6),
                "p1": round(item["p1"], 6),
                "p2": round(item["p2"], 6),
                "n_video": item["n_video"],
            }
        )
    return pd.DataFrame(rows)


def select_block_windows(
    block_dir: str | Path,
    *,
    win_px: int = 200,
    stride_px: int = 100,
    min_valid_frac: float = 0.90,
    min_class_frac: float = 0.05,
    n_pilot: int = 0,
    n_eval: int = 10,
    n_classes: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Load block rasters and select non-overlapping M5 mission windows."""
    bdir = Path(block_dir)
    with rasterio.open(bdir / "feat_valid.tif") as ds_v:
        fv = ds_v.read(1) == 1
        tf = ds_v.transform
    with rasterio.open(bdir / "label.tif") as ds_l:
        lbl = ds_l.read(1)
    valid = fv & (lbl != DISK_LABEL_NODATA)

    video_rc: tuple[np.ndarray, np.ndarray] | None = None
    vid_path = bdir / "video_obs.csv"
    if vid_path.exists():
        vdf = pd.read_csv(vid_path)
        vdf = vdf[vdf["video_class"] >= 0]
        if len(vdf) > 0:
            vr, vc = rowcol(
                tf,
                vdf["x"].to_numpy(dtype=np.float64),
                vdf["y"].to_numpy(dtype=np.float64),
            )
            video_rc = (np.asarray(vr, dtype=np.int64), np.asarray(vc, dtype=np.int64))

    return select_windows_from_arrays(
        valid=valid,
        labels=lbl,
        block_name=bdir.name,
        win_px=win_px,
        stride_px=stride_px,
        min_valid_frac=min_valid_frac,
        min_class_frac=min_class_frac,
        n_pilot=n_pilot,
        n_eval=n_eval,
        n_classes=n_classes,
        seed=seed,
        video_rc=video_rc,
    )
