"""Tests for M4 synthetic world (T4.5), vehicle geometry (T4.3, T4.7), and reference model."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import label as ndimage_label
from sklearn.linear_model import LogisticRegression

from benthic.common.seed import make_rng
from benthic.ipp.reference_model import BootstrapLogistic
from benthic.ipp.vehicle import (
    BUDGET_EPS,
    make_initial_state,
    observed_cells_along_segment,
    step_vehicle,
)
from benthic.ipp.world import IGNORE_LABEL, World, make_synthetic_world
from benthic.models.base import ProbClassifier
from benthic.models.metrics import mutual_information


def _mean_patch_size(labels: np.ndarray, n_classes: int) -> float:
    """Compute mean 4-connected component size (cells) across all habitat classes."""
    sizes: list[int] = []
    for k in range(n_classes):
        comp, n_comp = ndimage_label(labels == k)
        if n_comp > 0:
            counts = np.bincount(comp.ravel())[1:]
            sizes.extend(int(c) for c in counts)
    return float(np.mean(sizes)) if sizes else 0.0


def test_t4_5_synthetic_world_properties() -> None:
    """T4.5: Class proportions (+/-0.01), informative/imperfect features, corr_len patch size."""
    class_props = [0.50, 0.30, 0.20]
    k_classes = len(class_props)
    world = make_synthetic_world(
        H=80,
        W=80,
        K=k_classes,
        D=6,
        corr_len_m=30.0,
        class_props=class_props,
        feature_noise=0.9,
        cell_m=5.0,
        seed=123,
    )

    # 1) Class proportions within +/- 0.01
    counts = np.bincount(world.labels.ravel(), minlength=k_classes)
    empirical_props = counts / float(world.labels.size)
    np.testing.assert_allclose(empirical_props, class_props, atol=0.01)

    # 2) Features informative (> 1/K + 0.2) yet imperfect (< 0.99) on held-out split
    x_all = world.features.reshape(-1, world.n_features)
    y_all = world.labels.ravel()
    rng = make_rng(7)
    perm = rng.permutation(y_all.size)
    split = y_all.size // 2
    clf = LogisticRegression(max_iter=300, random_state=0)
    clf.fit(x_all[perm[:split]], y_all[perm[:split]])
    acc = float(clf.score(x_all[perm[split:]], y_all[perm[split:]]))
    assert acc > (1.0 / k_classes) + 0.2, f"Expected informative features, got acc={acc:.4f}"
    assert acc < 0.99, f"Expected imperfect features (<0.99), got acc={acc:.4f}"

    # 3) Larger corr_len_m yields larger mean patch size
    world_short = make_synthetic_world(
        H=64,
        W=64,
        K=3,
        D=4,
        corr_len_m=10.0,
        class_props=[0.5, 0.3, 0.2],
        feature_noise=0.9,
        cell_m=5.0,
        seed=99,
    )
    world_long = make_synthetic_world(
        H=64,
        W=64,
        K=3,
        D=4,
        corr_len_m=50.0,
        class_props=[0.5, 0.3, 0.2],
        feature_noise=0.9,
        cell_m=5.0,
        seed=99,
    )
    patch_short = _mean_patch_size(world_short.labels, 3)
    patch_long = _mean_patch_size(world_long.labels, 3)
    assert patch_long > patch_short, (
        f"Expected larger mean patch size for larger corr_len_m: "
        f"{patch_long:.2f} vs {patch_short:.2f}"
    )


def test_world_determinism_and_from_rasters_placeholder() -> None:
    """Same seed produces identical world; World.from_rasters raises NotImplementedError."""
    w1 = make_synthetic_world(32, 32, 3, 4, 20.0, [0.4, 0.35, 0.25], 0.8, 5.0, seed=5)
    w2 = make_synthetic_world(32, 32, 3, 4, 20.0, [0.4, 0.35, 0.25], 0.8, 5.0, seed=5)
    np.testing.assert_array_equal(w1.labels, w2.labels)
    np.testing.assert_array_equal(w1.features, w2.features)

    with pytest.raises(NotImplementedError):
        World.from_rasters("bathy.tif", "feat.tif", "label.tif")


def _make_unit_grid_world(h: int = 6, w: int = 6) -> World:
    """Small 1 m/cell grid world for analytical observation geometry tests."""
    labels = np.zeros((h, w), dtype=np.int64)
    features = np.zeros((h, w, 2), dtype=np.float64)
    valid = np.ones((h, w), dtype=bool)
    return World(labels=labels, features=features, cell_m=1.0, valid=valid, n_classes=3)


def test_t4_3_observation_geometry_analytical() -> None:
    """T4.3: Hand-calculated observed cell sets for horizontal, vertical, 45 deg, and corners."""
    world = _make_unit_grid_world(6, 6)
    obs_r = 0.5  # cell_m / 2

    # 1) Horizontal along row 2 centers: y = 2.5, x in [0.5, 3.5]
    # Exact centers at dist=0: (2,0), (2,1), (2,2), (2,3). Adjacent rows have dist=1.0 > 0.5.
    r_h, c_h = observed_cells_along_segment((0.5, 2.5), (3.5, 2.5), world, obs_r)
    assert set(zip(r_h.tolist(), c_h.tolist(), strict=True)) == {
        (2, 0),
        (2, 1),
        (2, 2),
        (2, 3),
    }

    # 2) Vertical along col 4 centers: x = 4.5, y in [1.5, 4.5]
    r_v, c_v = observed_cells_along_segment((4.5, 1.5), (4.5, 4.5), world, obs_r)
    assert set(zip(r_v.tolist(), c_v.tolist(), strict=True)) == {
        (1, 4),
        (2, 4),
        (3, 4),
        (4, 4),
    }

    # 3) 45-degree diagonal through centers: (0.5, 0.5) -> (3.5, 3.5)
    # Off-diagonal centers sit at perp distance 1/sqrt(2) ~= 0.7071 > 0.5.
    r_d, c_d = observed_cells_along_segment((0.5, 0.5), (3.5, 3.5), world, obs_r)
    assert set(zip(r_d.tolist(), c_d.tolist(), strict=True)) == {
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
    }

    # 4) Segment passing strictly through shared corner (2.0, 2.0) with slope 1/3:
    # Line: x - 3y + 4 = 0, norm = sqrt(10).
    # (1,0)->0, (1,1)->1/sqrt(10)~=0.316<=0.5, (1,2)->2/sqrt(10)~=0.632>0.5,
    # (2,1)->2/sqrt(10)~=0.632>0.5, (2,2)->1/sqrt(10)~=0.316<=0.5, (2,3)->0.
    r_c1, c_c1 = observed_cells_along_segment((0.5, 1.5), (3.5, 2.5), world, obs_r)
    assert set(zip(r_c1.tolist(), c_c1.tolist(), strict=True)) == {
        (1, 0),
        (1, 1),
        (2, 2),
        (2, 3),
    }

    # 5) Segment along shared horizontal edge passing through corner (2.0, 2.0):
    # (1.5, 2.0) -> (2.5, 2.0): cells (1,1),(1,2),(2,1),(2,2) have exact dist = 0.5 <= 0.5.
    r_c2, c_c2 = observed_cells_along_segment((1.5, 2.0), (2.5, 2.0), world, obs_r)
    assert set(zip(r_c2.tolist(), c_c2.tolist(), strict=True)) == {
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
    }

    # 6) Invalid cell excluded (T4.7)
    valid = np.ones((6, 6), dtype=bool)
    valid[2, 1] = False
    masked_world = World(
        labels=world.labels,
        features=world.features,
        cell_m=1.0,
        valid=valid,
        n_classes=3,
    )
    r_m, c_m = observed_cells_along_segment((0.5, 2.5), (3.5, 2.5), masked_world, obs_r)
    assert set(zip(r_m.tolist(), c_m.tolist(), strict=True)) == {(2, 0), (2, 2), (2, 3)}


def test_vehicle_budget_truncation_and_bounds() -> None:
    """Budget truncates final segment cleanly and waypoints are clipped to world bounds."""
    world = _make_unit_grid_world(6, 6)
    state = make_initial_state(start=(0.5, 2.5), budget_m=2.0, world=world)

    # Request target far outside the world (100.0, 2.5): clipped to 6.0, truncated to 2.0 -> x=2.5
    res = step_vehicle(state, target=(100.0, 2.5), world=world, obs_radius_m=0.5)
    assert res.truncated is True
    assert abs(res.distance_m - 2.0) <= BUDGET_EPS
    assert abs(state.total_distance_m - 2.0) <= BUDGET_EPS
    assert abs(state.remaining_budget_m) <= BUDGET_EPS
    assert abs(state.x - 2.5) <= BUDGET_EPS and abs(state.y - 2.5) <= BUDGET_EPS
    assert 0.0 <= state.x <= world.width_m
    assert 0.0 <= state.y <= world.height_m
    assert state.observed_labels[2, 0] != IGNORE_LABEL


def test_bootstrap_logistic_protocol_and_missing_classes() -> None:
    """BootstrapLogistic implements ProbClassifier and returns K columns on absent classes."""
    k_classes = 4
    model = BootstrapLogistic(n_classes=k_classes, n_members=8, seed=11)
    assert isinstance(model, ProbClassifier)

    rng = make_rng(11)
    x_query = rng.standard_normal((15, 5))

    # Case 1: Only 1 class observed
    x_one = rng.standard_normal((10, 5))
    y_one = np.full(10, 2, dtype=np.int64)
    model.fit(x_one, y_one)
    p_one = model.predict_proba(x_query)
    s_one = model.predict_proba_samples(x_query, n_samples=8)
    assert p_one.shape == (15, k_classes)
    assert s_one.shape == (8, 15, k_classes)
    np.testing.assert_allclose(np.sum(p_one, axis=1), 1.0, atol=1e-6)

    # Case 2: Only 2 of 4 classes observed (classes 0 and 3)
    x_two = np.vstack([rng.normal(-1.0, 0.8, (20, 5)), rng.normal(1.0, 0.8, (20, 5))])
    y_two = np.array([0] * 20 + [3] * 20, dtype=np.int64)
    model.fit(x_two, y_two)
    p_two = model.predict_proba(x_query)
    s_two = model.predict_proba_samples(x_query, n_samples=8)
    assert p_two.shape == (15, k_classes)
    assert s_two.shape == (8, 15, k_classes)
    np.testing.assert_allclose(np.sum(p_two, axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(p_two[:, [1, 2]], 0.0, atol=1e-12)
    # Epistemic disagreement across bootstrap members yields non-zero mutual information
    mi = mutual_information(s_two)
    assert float(np.mean(mi)) > 0.0
