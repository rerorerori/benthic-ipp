"""Real-data integration checks for processed Half Moon Bay and Bodega Head blocks (T1.8)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio

from benthic.data.split import verify_no_pixel_overlap

PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("results/figures")
EXPECTED_BLOCKS = ("offshore_half_moon_bay", "offshore_bodega_head")
MAX_PNG_BYTES = 1_048_576  # 1 MiB


@pytest.mark.data
@pytest.mark.parametrize("block_name", EXPECTED_BLOCKS)
def test_t1_8_real_block_outputs_and_integrity(block_name: str) -> None:
    """T1.8: Verify aligned rasters, metadata, video CSV, tiles CSV, and preview PNG."""
    block_dir = PROCESSED_DIR / block_name
    for fname in (
        "bathy.tif",
        "bs.tif",
        "bs_source.tif",
        "label.tif",
        "valid.tif",
        "meta.json",
        "norm_params.json",
        "video_obs.csv",
        f"tiles_{block_name}.csv",
    ):
        assert (block_dir / fname).is_file(), f"Missing {block_dir / fname}"

    meta = json.loads((block_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["grid"]["crs"] == "EPSG:32610"
    assert meta["grid"]["res_m"] == 5.0
    assert meta["valid_area_km2"] > 0.0

    # All 5 aligned rasters must share exact CRS, shape, and affine transform
    shapes = set()
    transforms = set()
    for raster_name in ("bathy.tif", "bs.tif", "bs_source.tif", "label.tif", "valid.tif"):
        with rasterio.open(block_dir / raster_name) as src:
            assert src.crs.to_epsg() == 32610
            shapes.add((src.height, src.width))
            transforms.add(tuple(src.transform)[:6])
    assert len(shapes) == 1
    assert len(transforms) == 1

    with rasterio.open(block_dir / "label.tif") as lsrc, rasterio.open(
        block_dir / "valid.tif"
    ) as vsrc:
        lbl = lsrc.read(1)
        val = vsrc.read(1)
    assert set(np.unique(lbl).tolist()).issubset({0, 1, 2, 255})
    assert set(np.unique(val).tolist()).issubset({0, 1})
    # Every valid pixel must have a valid class label in {0, 1, 2}
    assert np.all(lbl[val == 1] != 255)

    # Video observations and confusion matrix
    video_df = pd.read_csv(block_dir / "video_obs.csv")
    assert set(["x", "y", "major_geo", "video_class", "sc_class", "valid"]).issubset(
        video_df.columns
    )
    assert len(video_df) > 0
    assert meta["video_obs"]["points_paired_with_sc"] > 0

    # Tiles CSV and leak-free split for dev block
    tiles_df = pd.read_csv(block_dir / f"tiles_{block_name}.csv")
    assert list(tiles_df.columns) == ["row", "col", "split", "label"]
    assert len(tiles_df) > 0
    assert set(tiles_df["label"].unique()).issubset({0, 1, 2})
    if block_name == "offshore_half_moon_bay":
        assert set(tiles_df["split"].unique()) == {"train", "val", "test"}
        assert verify_no_pixel_overlap(tiles_df, patch_px=meta["tiles"]["patch_px"])
    else:
        assert set(tiles_df["split"].unique()) == {"test"}

    # Preview PNG exists and is < 1 MB
    png_path = FIGURES_DIR / f"data_{block_name}.png"
    assert png_path.is_file(), f"Missing preview PNG {png_path}"
    assert 0 < png_path.stat().st_size < MAX_PNG_BYTES
