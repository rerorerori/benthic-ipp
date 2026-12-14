"""Unit tests for M9 synthetic navigation drift (T9.2-T9.5).

CPU-only, synthetic worlds, runs in seconds.

# docs/specs/09-nav-drift.md, Sec. 5
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from benthic.ipp.drift import DriftModel, DriftTracker, PaddedLabelGrid, step_vehicle_with_drift
from benthic.ipp.loop import run_mission
from benthic.ipp.reference_model import BootstrapLogistic
from benthic.ipp.strategies import RandomStrategy
from benthic.ipp.vehicle import make_initial_state, observed_cells_along_segment
from benthic.ipp.world import World, make_synthetic_world


def test_t9_2_drift_magnitude_statistics_and_zero_sigma_exact() -> None:
    """T9.2: 1000 seeds 8 km median |e| in [80%, 100%] of kappa*8000; sigma_theta=0 exact."""
    kappa = 0.005
    n_steps = 320
    step_m = 25.0
    total_s = n_steps * step_m  # 8000 m

    mags = np.empty(1000, dtype=np.float64)
    for seed in range(1000):
        dm = DriftModel(kappa=kappa, sigma_theta_deg_per_sqrt_km=10.0, seed=seed)
        for _ in range(n_steps):
            dm.step(step_m)
        mags[seed] = dm.magnitude_m

    med = float(np.median(mags))
    expected = kappa * total_s
    assert 0.80 * expected <= med <= 1.00 * expected, (
        f"Median |e(8000)|={med:.3f} not in [80%, 100%] of {expected:.3f}"
    )

    # sigma_theta == 0 -> |e(s)| == kappa * s exact
    dm_det = DriftModel(kappa=kappa, sigma_theta_deg_per_sqrt_km=0.0, seed=7)
    for k in range(1, 21):
        dm_det.step(step_m)
        assert dm_det.magnitude_m == pytest.approx(kappa * k * step_m, abs=1e-12)

    # kappa == 0 -> error always (0, 0) and no RNG created
    dm_zero = DriftModel(kappa=0.0, sigma_theta_deg_per_sqrt_km=10.0, seed=7)
    assert dm_zero.is_zero and dm_zero._rng is None
    for _ in range(10):
        dm_zero.step(step_m)
    assert dm_zero.error == (0.0, 0.0) and dm_zero.magnitude_m == 0.0


def test_t9_3_constant_east_drift_pairs_feature_two_cells_east_of_label() -> None:
    """T9.3: Constant e=(10 m, 0) on 5 m grid pairs features[r, c+2] with labels[r, c]."""
    h, w, cell_m = 20, 20, 5.0
    valid = np.ones((h, w), dtype=bool)
    # Encode column index directly in feature 0 and label = col % 3
    cols_grid = np.broadcast_to(np.arange(w, dtype=np.float64)[None, :], (h, w))
    feats = np.stack([cols_grid, np.zeros_like(cols_grid)], axis=-1)
    labels = (np.arange(w, dtype=np.int64)[None, :] % 3).repeat(h, axis=0)
    world = World(labels=labels, features=feats, cell_m=cell_m, valid=valid, n_classes=3)

    # Constant error e = (10 m, 0) -> 2 cells east
    dm = DriftModel(kappa=0.0, sigma_theta_deg_per_sqrt_km=0.0, seed=0, initial_error=(10.0, 0.0))
    assert not dm.is_zero
    tracker = DriftTracker()
    state = make_initial_state(start=(50.0, 50.0), budget_m=200.0, world=world)

    step_vehicle_with_drift(
        state=state,
        target=(50.0, 75.0),
        world=world,
        obs_radius_m=2.5,
        drift_model=dm,
        tracker=tracker,
    )

    obs_r, obs_c = np.nonzero(state.observed_mask)
    assert obs_r.size > 0
    for r, c_hat in zip(obs_r, obs_c, strict=True):
        # Feature seen by model is at (r, c_hat), whose feature[0] == c_hat
        assert world.features[r, c_hat, 0] == float(c_hat)
        # Label written to observed_labels[r, c_hat] must come from true cell (r, c_hat - 2)
        c_true = int(c_hat) - 2
        assert state.observed_labels[r, c_hat] == world.labels[r, c_true]


def test_t9_4_planner_observed_mask_lies_on_estimated_path_not_true_path() -> None:
    """T9.4: With e=(25 m, 0), observed_mask matches estimated path cells, not true path cells."""
    h, w, cell_m = 40, 40, 5.0
    valid = np.ones((h, w), dtype=bool)
    labels = np.zeros((h, w), dtype=np.int64)
    feats = np.zeros((h, w, 2), dtype=np.float64)
    world = World(labels=labels, features=feats, cell_m=cell_m, valid=valid, n_classes=3)

    # Large constant error e = (25 m, 0) = 5 cells east
    dm = DriftModel(kappa=0.0, sigma_theta_deg_per_sqrt_km=0.0, seed=0, initial_error=(25.0, 0.0))
    tracker = DriftTracker()
    start_est = (100.0, 50.0)
    end_est = (100.0, 150.0)
    state = make_initial_state(start=start_est, budget_m=200.0, world=world)

    step_vehicle_with_drift(
        state=state,
        target=end_est,
        world=world,
        obs_radius_m=2.5,
        drift_model=dm,
        tracker=tracker,
    )

    est_r, est_c = observed_cells_along_segment(start_est, end_est, world, 2.5)
    true_r, true_c = observed_cells_along_segment(
        (start_est[0] - 25.0, start_est[1]), (end_est[0] - 25.0, end_est[1]), world, 2.5
    )

    est_mask = np.zeros((h, w), dtype=bool)
    est_mask[est_r, est_c] = True
    true_mask = np.zeros((h, w), dtype=bool)
    true_mask[true_r, true_c] = True

    assert np.array_equal(state.observed_mask, est_mask)
    assert not np.any(state.observed_mask & true_mask)


def test_t9_5_drift_rng_independent_of_planner_and_model_rng() -> None:
    """T9.5: Changing drift seed leaves planner RNG stream unchanged (same est waypoints)."""
    world = make_synthetic_world(
        H=40,
        W=40,
        K=3,
        D=4,
        corr_len_m=30.0,
        class_props=(0.34, 0.33, 0.33),
        feature_noise=0.5,
        cell_m=5.0,
        seed=42,
    )

    res_a = run_mission(
        world=world,
        strategy=RandomStrategy(step_m=15.0, n_candidates=16, seed=0),
        model=BootstrapLogistic(n_classes=3, n_members=3, seed=0),
        budget_m=250.0,
        init_transect_m=30.0,
        obs_radius_m=2.5,
        refit_every_m=100.0,
        n_samples=6,
        batch_size=512,
        seed=0,
        exact_refit=True,
        drift_model=DriftModel(kappa=0.005, seed=101),
    )
    res_b = run_mission(
        world=world,
        strategy=RandomStrategy(step_m=15.0, n_candidates=16, seed=0),
        model=BootstrapLogistic(n_classes=3, n_members=3, seed=0),
        budget_m=250.0,
        init_transect_m=30.0,
        obs_radius_m=2.5,
        refit_every_m=100.0,
        n_samples=6,
        batch_size=512,
        seed=0,
        exact_refit=True,
        drift_model=DriftModel(kappa=0.005, seed=999),
    )

    # Estimated waypoints from RandomStrategy must be bit-identical across drift seeds
    assert np.array_equal(res_a.waypoints, res_b.waypoints)
    # True waypoints must differ because drift seeds differed
    assert res_a.true_waypoints is not None and res_b.true_waypoints is not None
    assert not np.array_equal(res_a.true_waypoints, res_b.true_waypoints)


def test_sapma1_out_of_window_true_cell_reads_from_block_label_raster(tmp_path: Path) -> None:
    """SAPMA-1: True cells outside window read labels from parent block label.tif."""
    # Parent block: 30x30 cells (cell_m=5 m). Mission window: row0=5, col0=5, h=20, w=20.
    # Inside window all labels = 0; outside-left margin (block cols 0..4) all labels = 2.
    block_dir = tmp_path / "block"
    block_dir.mkdir(parents=True, exist_ok=True)
    block_labels = np.zeros((1, 30, 30), dtype=np.uint8)
    block_labels[0, :, 0:5] = 2
    with rasterio.open(
        block_dir / "label.tif",
        "w",
        driver="GTiff",
        height=30,
        width=30,
        count=1,
        dtype="uint8",
        crs="EPSG:32610",
        transform=from_origin(0.0, 150.0, 5.0, 5.0),
    ) as dst:
        dst.write(block_labels)

    win = (5, 5, 20, 20)
    pad_grid = PaddedLabelGrid.from_block_raster(block_dir, win, pad_px=5)

    world = World(
        labels=np.zeros((20, 20), dtype=np.int64),
        features=np.zeros((20, 20, 2), dtype=np.float64),
        cell_m=5.0,
        valid=np.ones((20, 20), dtype=bool),
        n_classes=3,
    )
    # Estimated path runs along left window edge x_est = 2.5 m (col 0).
    # Constant error e = (+15 m, 0) pushes true path to x_true = -12.5 m (win col -3, block col 2).
    dm = DriftModel(kappa=0.0, sigma_theta_deg_per_sqrt_km=0.0, seed=0, initial_error=(15.0, 0.0))
    tracker = DriftTracker()
    state = make_initial_state(start=(2.5, 20.0), budget_m=100.0, world=world)

    step_vehicle_with_drift(
        state=state,
        target=(2.5, 60.0),
        world=world,
        obs_radius_m=2.5,
        drift_model=dm,
        tracker=tracker,
        true_label_grid=pad_grid,
    )

    assert tracker.n_lost_true == 0
    assert tracker.n_lost_est == 0
    assert state.n_observed > 0
    obs_r, obs_c = np.nonzero(state.observed_mask)
    assert np.all(obs_c == 0)
    # All labels came from parent block cols 0..4 (label == 2), while est cells have ref label 0
    assert np.all(state.observed_labels[obs_r, obs_c] == 2)
    assert tracker.frac_mislabeled == pytest.approx(1.0)
