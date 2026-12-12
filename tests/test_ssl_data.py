"""Real-data verification test T2b.10 for M2b SSL embeddings (@pytest.mark.data).

Implements docs/specs/02-features.md §M2b.6 T2b.10.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio

from benthic.features.ssl.patches import compute_split_candidate_mask

PROCESSED_DIR = Path("data/processed")
BLOCKS = ("offshore_half_moon_bay", "offshore_bodega_head")
VARIANTS = ("depth_bs", "depth")
PATCH_PX = 32
HALF_PX = PATCH_PX // 2
BLOCK_PX = 200  # 1000 m / 5 m


@pytest.mark.data
def test_t2b10_real_data_ssl_rasters_and_leakage() -> None:
    """T2b.10: Verify ssl_<variant>.tif contract, meta, HMB test finiteness, and zero leakage."""
    for block in BLOCKS:
        block_dir = PROCESSED_DIR / block
        feat_path = block_dir / "features.tif"
        assert feat_path.exists(), f"Missing {feat_path}"

        with rasterio.open(feat_path) as ds_feat:
            feat_shape = ds_feat.shape
            feat_crs = ds_feat.crs
            feat_transform = ds_feat.transform

        for variant in VARIANTS:
            ssl_path = block_dir / f"ssl_{variant}.tif"
            meta_path = block_dir / f"ssl_{variant}_meta.json"
            assert ssl_path.exists(), f"Missing {ssl_path}"
            assert meta_path.exists(), f"Missing {meta_path}"

            with meta_path.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)

            with rasterio.open(ssl_path) as ds_ssl:
                assert ds_ssl.shape == feat_shape
                assert ds_ssl.crs == feat_crs
                assert ds_ssl.transform == feat_transform
                assert ds_ssl.count == int(meta["latent_dim"])
                assert list(ds_ssl.descriptions) == [
                    f"z{i:02d}" for i in range(int(meta["latent_dim"]))
                ]
                band0 = ds_ssl.read(1)
                n_finite_b0 = int(np.sum(np.isfinite(band0)))
                assert n_finite_b0 == int(meta["n_valid_cells"])

            if block == "offshore_half_moon_bay":
                tiles_df = pd.read_csv(block_dir / f"tiles_{block}.csv")
                test_tiles = tiles_df[tiles_df["split"] == "test"]
                rows = test_tiles["row"].to_numpy(dtype=np.int64)
                cols = test_tiles["col"].to_numpy(dtype=np.int64)
                with rasterio.open(ssl_path) as ds_ssl:
                    arr = ds_ssl.read()
                finite_at_test = np.all(np.isfinite(arr[:, rows, cols]), axis=0)
                finite_frac = float(np.mean(finite_at_test))
                assert finite_frac > 0.99, (
                    f"Unexpectedly low finite fraction on HMB test ({variant}): {finite_frac:.4f}"
                )

    # Verify zero pixel overlap between HMB train/val candidate patches and HMB test spatial blocks
    hmb_dir = PROCESSED_DIR / "offshore_half_moon_bay"
    with rasterio.open(hmb_dir / "bathy.tif") as ds_b, rasterio.open(hmb_dir / "bs.tif") as ds_s:
        bathy = ds_b.read(1)
        bs = ds_s.read(1)
    tiles_df = pd.read_csv(hmb_dir / "tiles_offshore_half_moon_bay.csv")

    test_tiles = tiles_df[tiles_df["split"] == "test"]
    test_blocks: set[tuple[int, int]] = set(
        zip(
            (test_tiles["row"].to_numpy(dtype=np.int64) // BLOCK_PX).tolist(),
            (test_tiles["col"].to_numpy(dtype=np.int64) // BLOCK_PX).tolist(),
            strict=True,
        )
    )
    h, w = bathy.shape
    test_block_mask = np.zeros((h, w), dtype=bool)
    for br, bc in test_blocks:
        r0 = br * BLOCK_PX
        c0 = bc * BLOCK_PX
        test_block_mask[r0 : min(r0 + BLOCK_PX, h), c0 : min(c0 + BLOCK_PX, w)] = True

    for split_name in ("train", "val"):
        cand_mask = compute_split_candidate_mask(
            bathy, bs, tiles_df, split=split_name, patch_px=PATCH_PX, max_invalid_frac=0.10
        )
        assert int(cand_mask.sum()) > 0
        rs, cs = np.nonzero(cand_mask)
        # Check bounding corners of every candidate patch against test_block_mask
        r_min = rs - HALF_PX
        r_max = rs - HALF_PX + PATCH_PX - 1
        c_min = cs - HALF_PX
        c_max = cs - HALF_PX + PATCH_PX - 1
        # Because blocks are axis-aligned squares of size 200 >= 32, a 32x32 patch intersects a
        # test block iff at least one of its 4 corners lies in a test block.
        hit = (
            test_block_mask[r_min, c_min]
            | test_block_mask[r_min, c_max]
            | test_block_mask[r_max, c_min]
            | test_block_mask[r_max, c_max]
        )
        assert not np.any(hit), f"{split_name} candidate patches leaked into HMB test blocks!"
