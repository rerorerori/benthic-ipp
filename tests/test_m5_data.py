"""Real-data acceptance tests for M5 (T5.1, T5.7, T5.8) marked @pytest.mark.data.

Implements docs/specs/05-experiments.md §8.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.windows import Window

from benthic.experiments.m5.models import make_model
from benthic.ipp.loop import run_mission
from benthic.ipp.strategies import make_strategy
from benthic.ipp.world import IGNORE_LABEL, World

HMB_DIR = Path("data/processed/offshore_half_moon_bay")


def _find_valid_crop(block_dir: Path, size_px: int = 60) -> tuple[int, int, int, int]:
    """Find a real crop of ``size_px x size_px`` with >=90% valid cells and all 3 classes."""
    with (
        rasterio.open(block_dir / "feat_valid.tif") as ds_v,
        rasterio.open(block_dir / "label.tif") as ds_l,
    ):
        fv = ds_v.read(1) == 1
        lbl = ds_l.read(1)
    valid = fv & (lbl != 255)
    h, w = valid.shape
    for r0 in range(0, h - size_px + 1, size_px):
        for c0 in range(0, w - size_px + 1, size_px):
            v = valid[r0 : r0 + size_px, c0 : c0 + size_px]
            if float(np.mean(v)) < 0.90:
                continue
            y = lbl[r0 : r0 + size_px, c0 : c0 + size_px][v]
            counts = np.bincount(y, minlength=3)
            if np.all(counts >= int(0.05 * y.size)):
                return (r0, c0, size_px, size_px)
    raise RuntimeError("Could not find a valid real-data crop for M5 data tests.")


# ---------------------------------------------------------------------------
# T5.1: World.from_rasters contract on real HMB rasters
# ---------------------------------------------------------------------------
@pytest.mark.data
def test_t5_1_world_from_rasters_real() -> None:
    """T5.1: Random 20 cells match rasterio, nodata->-1/invalid, missing band error, no leakage."""
    with (HMB_DIR / "features_meta.json").open("r", encoding="utf-8") as fh:
        meta = json.load(fh)
    all_bands: list[str] = list(meta["band_names"])
    assert "label" not in all_bands
    assert "bs_source" not in all_bands

    # Select a subset of bands out of original order to verify by-name selection
    sel_bands = ["bs_mean_r9", "depth", "slope_deg", "vrm_r3"]
    row0, col0, h, w = 1000, 1000, 80, 80
    world = World.from_rasters(
        HMB_DIR,
        window=(row0, col0, h, w),
        feature_bands=sel_bands,
        n_classes=3,
    )
    assert world.height == h and world.width == w
    assert world.n_features == len(sel_bands)
    assert world.cell_m == pytest.approx(5.0, abs=1e-9)

    win = Window(col0, row0, w, h)
    band_indices = [all_bands.index(b) + 1 for b in sel_bands]
    with (
        rasterio.open(HMB_DIR / "features.tif") as ds_f,
        rasterio.open(HMB_DIR / "feat_valid.tif") as ds_v,
        rasterio.open(HMB_DIR / "label.tif") as ds_l,
    ):
        raw_feat = ds_f.read(band_indices, window=win).astype(np.float64)  # (D, h, w)
        raw_fv = ds_v.read(1, window=win) == 1
        raw_lbl = ds_l.read(1, window=win)

    rng = np.random.default_rng(42)
    rs = rng.integers(0, h, size=20)
    cs = rng.integers(0, w, size=20)
    for r, c in zip(rs.tolist(), cs.tolist(), strict=True):
        expected_valid = bool(raw_fv[r, c] and raw_lbl[r, c] != 255)
        assert bool(world.valid[r, c]) is expected_valid
        if raw_lbl[r, c] == 255:
            assert int(world.labels[r, c]) == IGNORE_LABEL
            assert bool(world.valid[r, c]) is False
        else:
            assert int(world.labels[r, c]) == int(raw_lbl[r, c])
        if expected_valid:
            np.testing.assert_allclose(world.features[r, c], raw_feat[:, r, c], atol=1e-6, rtol=0.0)

    # Missing band name must raise ValueError
    with pytest.raises(ValueError, match="Unknown feature band"):
        World.from_rasters(HMB_DIR, window=(row0, col0, 16, 16), feature_bands=["nonexistent_band"])

    # Forbidden leakage band names must raise ValueError
    for bad in ("label", "bs_source"):
        with pytest.raises(ValueError):
            World.from_rasters(HMB_DIR, window=(row0, col0, 16, 16), feature_bands=[bad])


# ---------------------------------------------------------------------------
# T5.7: Leakage check — shuffling unobserved labels cannot change trajectory
# ---------------------------------------------------------------------------
@pytest.mark.data
@pytest.mark.parametrize("strategy_name", ["entropy_greedy", "bald_greedy", "thesis_hybrid"])
def test_t5_7_no_label_leakage_real(strategy_name: str) -> None:
    """T5.7: Shuffling unobserved labels leaves first 3 refits' trajectory unchanged."""
    win = _find_valid_crop(HMB_DIR, size_px=60)
    world_orig = World.from_rasters(HMB_DIR, window=win, n_classes=3)

    model_cfg = {
        "n_classes": 3,
        "ensemble": {
            "n_members": 2,
            "hidden_dims": [16],
            "epochs": 8,
            "lr": 1e-2,
            "weight_decay": 5.0,
            "train_batch_size": 64,
            "batch_size": 512,
            "device": "cpu",
        },
    }

    def _run_short(world: World):
        strat = make_strategy(
            strategy_name,
            step_m=20.0,
            n_candidates=8,
            obs_radius_m=2.5,
            lane_spacing_m=60.0,
            replan_m=80.0,
            goal_block_m=60.0,
            goal_len_m=120.0,
            seed=0,
        )
        model = make_model("ensemble", model_cfg, seed=0)
        return run_mission(
            world=world,
            strategy=strat,
            model=model,
            budget_m=300.0,
            init_transect_m=50.0,
            obs_radius_m=2.5,
            refit_every_m=100.0,
            n_samples=4,
            batch_size=512,
            seed=0,
            exact_refit=True,
        )

    res_orig = _run_short(world_orig)
    assert res_orig.n_refits >= 3

    # Shuffle labels ONLY on unobserved valid cells
    rng = np.random.default_rng(999)
    unobs_valid = world_orig.valid & (~res_orig.observed_mask)
    shuffled_labels = world_orig.labels.copy()
    vals = shuffled_labels[unobs_valid].copy()
    rng.shuffle(vals)
    shuffled_labels[unobs_valid] = vals

    world_shuf = World(
        labels=shuffled_labels,
        features=world_orig.features,
        cell_m=world_orig.cell_m,
        valid=world_orig.valid,
        n_classes=world_orig.n_classes,
    )
    res_shuf = _run_short(world_shuf)

    np.testing.assert_allclose(res_orig.waypoints, res_shuf.waypoints, atol=1e-12, rtol=0.0)
    np.testing.assert_array_equal(res_orig.observed_mask, res_shuf.observed_mask)


# ---------------------------------------------------------------------------
# T5.8: End-to-end smoke test on 60x60 real crop with GP, B=1000, < 90s
# ---------------------------------------------------------------------------
@pytest.mark.data
def test_t5_8_end_to_end_real_gp(tmp_path: Path) -> None:
    """T5.8: 60x60 real crop, 2 strategies x 1 seed, GP, B=1000, < 90s, valid curve.csv."""
    t0 = time.perf_counter()
    win = _find_valid_crop(HMB_DIR, size_px=60)
    world = World.from_rasters(HMB_DIR, window=win, n_classes=3)

    model_cfg = {
        "n_classes": 3,
        "gp": {
            "n_inducing": 32,
            "epochs": 40,
            "lr": 5e-2,
            "train_batch_size": 128,
            "n_mc_samples": 16,
            "num_likelihood_samples": 8,
            "learn_inducing_locations": True,
            "kmeans_n_init": 1,
            "batch_size": 1024,
            "device": "cpu",
        },
    }

    for strat_name in ("lawnmower", "bald_greedy"):
        strat = make_strategy(
            strat_name,
            step_m=25.0,
            n_candidates=16,
            obs_radius_m=2.5,
            lane_spacing_m=100.0,
            replan_m=150.0,
            goal_block_m=100.0,
            goal_len_m=200.0,
            seed=0,
        )
        model = make_model("gp", model_cfg, seed=0)
        res = run_mission(
            world=world,
            strategy=strat,
            model=model,
            budget_m=1000.0,
            init_transect_m=100.0,
            obs_radius_m=2.5,
            refit_every_m=500.0,
            n_samples=16,
            batch_size=1024,
            seed=0,
            exact_refit=True,
            output_dir=tmp_path,
            exp_name="smoke",
        )
        assert res.run_dir is not None and (res.run_dir / "curve.csv").exists()
        df = res.curve
        for col in ("dist_m", "n_obs", "acc", "macro_f1", "nll", "brier", "ece", "nll_unobs"):
            assert col in df.columns
        dists = df["dist_m"].to_numpy(dtype=np.float64)
        assert np.all(np.diff(dists) > 0.0)
        np.testing.assert_allclose(dists, np.array([100.0, 500.0, 1000.0]), atol=1e-9, rtol=0.0)

    elapsed = time.perf_counter() - t0
    assert elapsed < 90.0, f"T5.8 took {elapsed:.1f}s (>= 90s budget)"
