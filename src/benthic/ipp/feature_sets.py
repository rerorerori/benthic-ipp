"""Feature-set loader (H, Z, HZ) and HMB tile-leakage audit for M8.

# docs/specs/08-learned-features.md, Sec. 2 & Sec. 5 (T8.1, T8.2, T8.4)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from benthic.ipp.world import World

FEATURE_SETS: tuple[str, ...] = ("H", "Z", "HZ")
DEFAULT_SSL_FILENAME: str = "ssl_depth_bs.tif"
DEFAULT_TILE_SIZE_PX: int = 16


def load_world_for_feature_set(
    block_dir: str | Path,
    *,
    feature_set: str = "H",
    window: tuple[int, int, int, int] | None = None,
    feature_bands: Sequence[str] | None = None,
    n_classes: int = 3,
    ssl_filename: str = DEFAULT_SSL_FILENAME,
    intersect_ssl_valid: bool = False,
) -> tuple[World, dict[str, int | float]]:
    """Load a :class:`World` for ``feature_set in {'H', 'Z', 'HZ'}``.

    - ``H`` (with ``intersect_ssl_valid=False``): delegates directly to
      :meth:`World.from_rasters` for bit-exact identity with M5 (T8.3).
    - ``Z``: loads 32-band ``ssl_depth_bs.tif`` on the exact same grid as
      ``features.tif``; valid mask is ``H_valid & all(isfinite(Z))`` (T8.1, T8.4).
    - ``HZ``: concatenates H (17 bands, bit-identical to H; T8.2) + Z (32 bands) = 49
      bands on the same intersection valid mask.

    Returns ``(world, mask_stats)`` where ``mask_stats`` reports ``n_h_valid``,
    ``n_inter_valid``, ``n_dropped``, and ``drop_frac``.
    """
    fset = str(feature_set).upper()
    if fset not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set {feature_set!r}; expected one of {FEATURE_SETS}.")

    h_world = World.from_rasters(
        block_dir,
        window=window,
        feature_bands=feature_bands,
        n_classes=n_classes,
    )
    n_h_valid = int(np.sum(h_world.valid))

    if fset == "H" and not intersect_ssl_valid:
        return h_world, {
            "n_h_valid": n_h_valid,
            "n_inter_valid": n_h_valid,
            "n_dropped": 0,
            "drop_frac": 0.0,
        }

    bdir = Path(block_dir)
    ssl_path = bdir / ssl_filename
    if not ssl_path.exists():
        raise FileNotFoundError(f"SSL feature raster not found: {ssl_path}")

    rio_win = None
    if window is not None:
        row0, col0, h, w = (int(v) for v in window)
        rio_win = Window(col0, row0, w, h)

    with rasterio.open(bdir / "features.tif") as ds_h, rasterio.open(ssl_path) as ds_z:
        if ds_h.shape != ds_z.shape or ds_h.transform != ds_z.transform or ds_h.crs != ds_z.crs:
            raise ValueError(
                f"Grid mismatch between features.tif and {ssl_filename}: "
                f"shape {ds_h.shape} vs {ds_z.shape}, "
                f"transform {ds_h.transform} vs {ds_z.transform}, "
                f"crs {ds_h.crs} vs {ds_z.crs}."
            )
        z_chw = ds_z.read(window=rio_win).astype(np.float64)

    z_feats = np.moveaxis(z_chw, 0, -1)  # (H, W, 32)
    z_finite = np.all(np.isfinite(z_feats), axis=2)
    inter_valid = h_world.valid & z_finite
    n_inter = int(np.sum(inter_valid))
    n_dropped = n_h_valid - n_inter
    drop_frac = float(n_dropped) / float(n_h_valid) if n_h_valid > 0 else 0.0

    if fset == "Z":
        feats = z_feats
    elif fset == "HZ":
        feats = np.concatenate([h_world.features, z_feats], axis=2)
    else:
        feats = h_world.features

    world = World(
        labels=h_world.labels,
        features=feats,
        cell_m=h_world.cell_m,
        valid=inter_valid,
        n_classes=int(n_classes),
    )
    return world, {
        "n_h_valid": n_h_valid,
        "n_inter_valid": n_inter,
        "n_dropped": n_dropped,
        "drop_frac": drop_frac,
    }


def compute_window_tile_leakage(
    windows_df: pd.DataFrame,
    tiles_csv: str | Path,
    *,
    block_name: str = "offshore_half_moon_bay",
    tile_size_px: int = DEFAULT_TILE_SIZE_PX,
) -> pd.DataFrame:
    """Compute per-window overlap fraction with M2b CAE train/val/test tiles (Spec 08 §2).

    Each tile row ``(row, col)`` in ``tiles_csv`` covers pixels
    ``[row, row + tile_size_px) x [col, col + tile_size_px)``.
    Reports the fraction of each window's pixels overlapped by ``train``, ``val``,
    ``train_or_val`` (seen unlabeled by CAE), and ``test`` tiles.
    """
    tiles = pd.read_csv(tiles_csv)
    wins = windows_df[
        (windows_df["block"] == block_name) & (windows_df["role"] == "eval")
    ].reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    t_rows = tiles["row"].to_numpy(dtype=np.int64)
    t_cols = tiles["col"].to_numpy(dtype=np.int64)
    t_splits = tiles["split"].astype(str).to_numpy()

    for wrow in wins.itertuples(index=False):
        r0, c0, h, w = int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w)
        r1, c1 = r0 + h, c0 + w
        total_px = h * w

        # Select tiles intersecting [r0, r1) x [c0, c1)
        hit = (
            (t_rows + tile_size_px > r0)
            & (t_rows < r1)
            & (t_cols + tile_size_px > c0)
            & (t_cols < c1)
        )
        split_masks: dict[str, np.ndarray] = {
            "train": np.zeros((h, w), dtype=bool),
            "val": np.zeros((h, w), dtype=bool),
            "test": np.zeros((h, w), dtype=bool),
        }
        for tr, tc, sp in zip(t_rows[hit], t_cols[hit], t_splits[hit], strict=True):
            if sp not in split_masks:
                continue
            rr0 = max(r0, int(tr)) - r0
            rr1 = min(r1, int(tr) + tile_size_px) - r0
            cc0 = max(c0, int(tc)) - c0
            cc1 = min(c1, int(tc) + tile_size_px) - c0
            split_masks[sp][rr0:rr1, cc0:cc1] = True

        train_or_val = split_masks["train"] | split_masks["val"]
        rows.append(
            {
                "window_id": str(wrow.window_id),
                "train_frac": float(split_masks["train"].sum()) / total_px,
                "val_frac": float(split_masks["val"].sum()) / total_px,
                "train_or_val_frac": float(train_or_val.sum()) / total_px,
                "test_frac": float(split_masks["test"].sum()) / total_px,
            }
        )
    return pd.DataFrame(rows)
