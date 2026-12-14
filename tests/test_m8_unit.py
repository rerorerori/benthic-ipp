"""Unit tests for M8 feature-set loader (H, Z, HZ) and leakage audit (T8.1, T8.2, T8.4).

CPU-only, synthetic GeoTIFFs in tmp_path, runs in seconds.

# docs/specs/08-learned-features.md, Sec. 5
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from benthic.ipp.feature_sets import compute_window_tile_leakage, load_world_for_feature_set


def _write_synth_block(tmp_path: Path, h: int = 20, w: int = 20) -> Path:
    bdir = tmp_path / "synth_block"
    bdir.mkdir(parents=True, exist_ok=True)
    transform = from_origin(0.0, float(h * 5), 5.0, 5.0)
    crs = "EPSG:32610"

    rng = np.random.default_rng(0)
    h_bands = [f"h{i:02d}" for i in range(17)]
    h_data = rng.standard_normal((17, h, w)).astype(np.float32)
    z_data = rng.standard_normal((32, h, w)).astype(np.float32)
    # Put NaN border in Z on 3 cells to verify T8.1 & T8.4 intersection
    z_data[0, 0, 0] = np.nan
    z_data[5, 0, 1] = np.nan
    z_data[31, 1, 0] = np.nan

    feat_valid = np.ones((1, h, w), dtype=np.uint8)
    feat_valid[0, h - 1, w - 1] = 0
    labels = rng.integers(0, 3, size=(1, h, w), dtype=np.uint8)
    labels[0, h - 1, w - 2] = 255

    with (bdir / "features_meta.json").open("w", encoding="utf-8") as fh:
        json.dump({"band_names": h_bands}, fh)

    for fname, arr, dtype in (
        ("features.tif", h_data, "float32"),
        ("ssl_depth_bs.tif", z_data, "float32"),
        ("feat_valid.tif", feat_valid, "uint8"),
        ("label.tif", labels, "uint8"),
    ):
        with rasterio.open(
            bdir / fname,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=arr.shape[0],
            dtype=dtype,
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(arr)
    return bdir


def test_t8_1_t8_2_t8_4_feature_sets_and_intersection_mask(tmp_path: Path) -> None:
    """T8.1, T8.2, T8.4: grid alignment, HZ[:17] == H bit-exact, and Z NaN cells dropped."""
    bdir = _write_synth_block(tmp_path)

    w_h, st_h = load_world_for_feature_set(bdir, feature_set="H")
    w_z, st_z = load_world_for_feature_set(bdir, feature_set="Z")
    w_hz, st_hz = load_world_for_feature_set(bdir, feature_set="HZ")

    assert w_h.n_features == 17
    assert w_z.n_features == 32
    assert w_hz.n_features == 49
    assert st_h["n_dropped"] == 0
    # 3 NaN cells in Z among H_valid cells must be dropped in both Z and HZ
    assert st_z["n_dropped"] == 3
    assert st_hz["n_dropped"] == 3
    assert np.array_equal(w_z.valid, w_hz.valid)
    assert not w_z.valid[0, 0] and not w_z.valid[0, 1] and not w_z.valid[1, 0]
    assert np.all(np.isfinite(w_z.features[w_z.valid]))
    assert np.all(np.isfinite(w_hz.features[w_hz.valid]))

    # T8.2: first 17 bands of HZ are bit-identical to H
    assert np.array_equal(w_hz.features[:, :, :17], w_h.features, equal_nan=True)
    assert np.array_equal(w_hz.features[:, :, 17:], w_z.features, equal_nan=True)


def test_t8_1_grid_mismatch_raises(tmp_path: Path) -> None:
    """T8.1: mismatched SSL grid shape raises ValueError."""
    bdir = _write_synth_block(tmp_path, h=20, w=20)
    # Overwrite ssl_depth_bs.tif with wrong shape (10x10)
    with rasterio.open(
        bdir / "ssl_depth_bs.tif",
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=32,
        dtype="float32",
        crs="EPSG:32610",
        transform=from_origin(0.0, 50.0, 5.0, 5.0),
    ) as dst:
        dst.write(np.zeros((32, 10, 10), dtype=np.float32))

    with pytest.raises(ValueError, match="Grid mismatch"):
        load_world_for_feature_set(bdir, feature_set="Z")


def test_window_tile_leakage_exact(tmp_path: Path) -> None:
    """Leakage helper computes exact pixel overlap fractions for train/val/test tiles."""
    tiles_csv = tmp_path / "tiles.csv"
    pd.DataFrame(
        [
            {"row": 0, "col": 0, "split": "train", "label": 0},
            {"row": 0, "col": 16, "split": "val", "label": 1},
            {"row": 16, "col": 0, "split": "test", "label": 2},
        ]
    ).to_csv(tiles_csv, index=False)

    wins = pd.DataFrame(
        [
            {
                "block": "offshore_half_moon_bay",
                "window_id": "w0",
                "role": "eval",
                "row0": 0,
                "col0": 0,
                "h": 32,
                "w": 32,
            }
        ]
    )
    out = compute_window_tile_leakage(wins, tiles_csv, tile_size_px=16)
    assert len(out) == 1
    assert out.iloc[0]["train_frac"] == pytest.approx(0.25)
    assert out.iloc[0]["val_frac"] == pytest.approx(0.25)
    assert out.iloc[0]["train_or_val_frac"] == pytest.approx(0.50)
    assert out.iloc[0]["test_frac"] == pytest.approx(0.25)
