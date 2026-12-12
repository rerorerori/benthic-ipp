"""Real-data verification tests for M2a handcrafted features (@pytest.mark.data)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio

BLOCKS: tuple[str, ...] = ("offshore_half_moon_bay", "offshore_bodega_head")


@pytest.mark.data
@pytest.mark.parametrize("block_name", BLOCKS)
def test_t2_5_real_block_features_match_meta(block_name: str) -> None:
    """T2.5: Real features.tif band count, names, CRS, shape, and validity match metadata."""
    bdir = Path("data/processed") / block_name
    feat_path = bdir / "features.tif"
    valid_path = bdir / "feat_valid.tif"
    meta_path = bdir / "features_meta.json"
    bathy_path = bdir / "bathy.tif"

    assert feat_path.exists(), f"Missing {feat_path}; run scripts/make_features.py first."
    assert valid_path.exists(), f"Missing {valid_path}."
    assert meta_path.exists(), f"Missing {meta_path}."

    with meta_path.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    with rasterio.open(bathy_path) as ds_b, rasterio.open(feat_path) as ds_f, rasterio.open(
        valid_path
    ) as ds_v:
        assert ds_f.crs == ds_b.crs
        assert ds_f.transform == ds_b.transform
        assert (ds_f.height, ds_f.width) == (ds_b.height, ds_b.width)
        assert (ds_v.height, ds_v.width) == (ds_b.height, ds_b.width)

        assert ds_f.count == meta["n_bands"]
        assert list(ds_f.descriptions) == meta["band_names"]
        # Ensure label / bs_source were never included as feature bands
        assert "label" not in meta["band_names"]
        assert "bs_source" not in meta["band_names"]

        fv = ds_v.read(1) == 1
        assert int(np.sum(fv)) == meta["feat_valid_pixels"]
        assert meta["feat_valid_pixels"] > 0

        # Spot-check every band is strictly finite on all feat_valid pixels
        for band_idx in range(1, ds_f.count + 1):
            band = ds_f.read(band_idx)
            assert np.all(np.isfinite(band[fv])), (
                f"Band {ds_f.descriptions[band_idx - 1]} has non-finite values inside feat_valid."
            )
