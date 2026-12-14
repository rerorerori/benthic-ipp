"""Unit tests for M7 feature-space coverage strategies (T7.1-T7.5).

CPU-only, synthetic worlds, runs in seconds.

# docs/specs/07-feature-cover.md, Sec. 5 & SAPMA-1
"""

from __future__ import annotations

import numpy as np

from benthic.ipp.fcover import (
    CoverThenAdaptStrategy,
    FCoverEntHybridStrategy,
    FCoverHybridStrategy,
    cluster_coverage_metrics,
    compute_delta,
    fit_feature_clusters,
)
from benthic.ipp.loop import run_mission
from benthic.ipp.reference_model import BootstrapLogistic
from benthic.ipp.strategies import (
    Belief,
    ThesisHybridStrategy,
    build_belief_from_probs,
    make_strategy,
)
from benthic.ipp.vehicle import make_initial_state
from benthic.ipp.world import World, make_synthetic_world


def _make_toy_world(h: int = 40, w: int = 40, cell_m: float = 5.0) -> World:
    return make_synthetic_world(
        H=h,
        W=w,
        K=3,
        D=6,
        corr_len_m=30.0,
        class_props=(0.34, 0.33, 0.33),
        feature_noise=0.5,
        cell_m=cell_m,
        seed=123,
    )


class _ExplicitEntropyHybrid(ThesisHybridStrategy):
    """Subclass explicitly overriding _cell_utility to return belief.entropy."""

    def _cell_utility(self, state, world, belief: Belief) -> np.ndarray:
        del state, world
        return belief.entropy


def test_t7_1_utility_entropy_bit_identical_synthetic_five_seeds() -> None:
    """T7.1 (synthetic): u = entropy generalized strategy is bit-identical to thesis_hybrid."""
    world = _make_toy_world(h=40, w=40, cell_m=5.0)
    for seed in range(5):
        s_base = ThesisHybridStrategy(
            step_m=10.0,
            n_candidates=16,
            obs_radius_m=2.5,
            replan_m=50.0,
            goal_block_m=40.0,
            goal_len_m=80.0,
            seed=seed,
        )
        s_gen = _ExplicitEntropyHybrid(
            step_m=10.0,
            n_candidates=16,
            obs_radius_m=2.5,
            replan_m=50.0,
            goal_block_m=40.0,
            goal_len_m=80.0,
            seed=seed,
        )
        res_base = run_mission(
            world=world,
            strategy=s_base,
            model=BootstrapLogistic(n_classes=3, n_members=3, seed=seed),
            budget_m=300.0,
            init_transect_m=30.0,
            obs_radius_m=2.5,
            refit_every_m=100.0,
            n_samples=6,
            batch_size=512,
            seed=seed,
            exact_refit=True,
        )
        res_gen = run_mission(
            world=world,
            strategy=s_gen,
            model=BootstrapLogistic(n_classes=3, n_members=3, seed=seed),
            budget_m=300.0,
            init_transect_m=30.0,
            obs_radius_m=2.5,
            refit_every_m=100.0,
            n_samples=6,
            batch_size=512,
            seed=seed,
            exact_refit=True,
        )
        assert np.array_equal(res_gen.waypoints, res_base.waypoints)
        assert np.array_equal(res_gen.observed_mask, res_base.observed_mask)
        for col in res_base.curve.columns:
            assert np.array_equal(
                res_gen.curve[col].to_numpy(),
                res_base.curve[col].to_numpy(),
                equal_nan=True,
            ), f"seed={seed} mismatch on {col}"


def test_t7_2_kmeans_reproducible_and_label_independent() -> None:
    """T7.2: k-means is reproducible with same seed and completely independent of labels."""
    world = _make_toy_world(h=30, w=30, cell_m=5.0)
    c1 = fit_feature_clusters(world.features, world.valid, K=8, seed=0, n_init=4)
    c2 = fit_feature_clusters(world.features, world.valid, K=8, seed=0, n_init=4)
    assert np.array_equal(c1.cluster_ids, c2.cluster_ids)
    assert np.allclose(c1.pi, c2.pi, atol=1e-15)
    assert np.isclose(c1.pi.sum(), 1.0, atol=1e-12)

    # Replace labels with fake labels -> identical features/valid gives identical clusters
    fake_labels = (world.labels + 1) % world.n_classes
    world_fake = World(
        labels=fake_labels,
        features=world.features.copy(),
        cell_m=world.cell_m,
        valid=world.valid.copy(),
        n_classes=world.n_classes,
    )
    c_fake = fit_feature_clusters(world_fake.features, world_fake.valid, K=8, seed=0, n_init=4)
    assert np.array_equal(c1.cluster_ids, c_fake.cluster_ids)


def test_t7_3_delta_hand_calculation() -> None:
    """T7.3: delta(n_obs) = 1 / (1 + n_obs / m) matches exact analytical values."""
    delta = compute_delta(np.array([0, 10, 30]), m=10.0)
    assert np.allclose(delta, np.array([1.0, 0.5, 0.25]), atol=1e-15)


def test_t7_4_toy_world_fcover_prefers_far_unsampled_cluster() -> None:
    """T7.4: Two feature clusters — near one heavily sampled, far one unsampled -> picks far."""
    # 20x100 grid, cell_m=5 m -> 100 m x 500 m, 5 horizontal blocks of 100 m each:
    # Block (0, 0) [x in 0..100]: cluster 0 (start here)
    # Block (0, 1) [x in 100..200]: cluster 0 (near, already heavily observed -> delta ~ 0)
    # Block (0, 2) [x in 200..300]: cluster 0 (heavily observed)
    # Block (0, 3) [x in 300..400]: cluster 1 (far, NEVER observed -> delta = 1.0)
    # Block (0, 4) [x in 400..500]: cluster 0
    h, w, cell_m = 20, 100, 5.0
    valid = np.ones((h, w), dtype=bool)
    labels = np.zeros((h, w), dtype=np.int64)
    feats = np.zeros((h, w, 2), dtype=np.float64)
    feats[:, 60:80, :] = 10.0  # distinct cluster 1 in block (0, 3)
    world = World(labels=labels, features=feats, cell_m=cell_m, valid=valid, n_classes=3)

    probs = np.full((h, w, 3), 1.0 / 3.0, dtype=np.float64)
    belief = build_belief_from_probs(probs, valid)
    state = make_initial_state(start=(50.0, 50.0), budget_m=2000.0, world=world)
    # Heavily sample cluster 0 (200 cells in block (0, 0) -> delta_0 = 1 / (1 + 200/10) = 0.0476)
    state.observed_mask[:, 0:10] = True

    strat = FCoverHybridStrategy(
        step_m=10.0,
        n_candidates=16,
        obs_radius_m=2.5,
        replan_m=100.0,
        goal_block_m=100.0,
        goal_len_m=400.0,
        seed=0,
        k_clusters=2,
        m_scale=10.0,
        kmeans_seed=0,
        kmeans_n_init=4,
    )
    strat._visited_blocks.add((0, 0))
    _ = strat.select_global_goal(state, world, belief)
    assert strat._current_goal_block == (0, 3), (
        f"Expected far unsampled cluster block (0, 3), got {strat._current_goal_block}"
    )


def test_t7_5_cover_then_adapt_handoff_distance_and_mask_preserved() -> None:
    """T7.5: Lawnmower phase ends at rho*B (±1 step) and observed_mask is preserved at handoff."""
    # 1000 m x 1000 m synthetic window (B = 8000 m, rho = 0.5 -> switch at 4000 m)
    world = make_synthetic_world(
        H=200,
        W=200,
        K=3,
        D=4,
        corr_len_m=60.0,
        class_props=(0.34, 0.33, 0.33),
        feature_noise=0.5,
        cell_m=5.0,
        seed=7,
    )
    budget_m = 8000.0
    rho = 0.5
    step_m = 25.0
    strat = CoverThenAdaptStrategy(
        step_m=step_m,
        n_candidates=16,
        obs_radius_m=2.5,
        replan_m=300.0,
        goal_block_m=200.0,
        goal_len_m=400.0,
        seed=0,
        budget_m=budget_m,
        rho=rho,
        lane_spacing_tol_m=1.0,
    )
    res = run_mission(
        world=world,
        strategy=strat,
        model=BootstrapLogistic(n_classes=3, n_members=3, seed=0),
        budget_m=budget_m,
        init_transect_m=200.0,
        obs_radius_m=2.5,
        refit_every_m=2000.0,
        n_samples=4,
        batch_size=4096,
        seed=0,
        exact_refit=True,
    )

    assert strat.handoff_dist_m is not None
    assert abs(strat.handoff_dist_m - rho * budget_m) <= step_m + 1e-6
    assert strat.lane_spacing_m is not None and strat.lane_spacing_m > 0.0
    # Observed cells grow monotonically across handoff (4000 m -> 8000 m)
    row_4k = res.curve.iloc[(res.curve["dist_m"] - 4000.0).abs().argmin()]
    row_8k = res.curve.iloc[-1]
    assert int(row_8k["n_obs"]) > int(row_4k["n_obs"]) > 0


def test_make_strategy_m7_variants_and_cluster_coverage_helper() -> None:
    """Factory creates all 3 M7 strategies and cluster_coverage_metrics returns valid bounds."""
    for name, cls in (
        ("fcover_hybrid", FCoverHybridStrategy),
        ("fcover_ent_hybrid", FCoverEntHybridStrategy),
        ("cover_then_adapt", CoverThenAdaptStrategy),
    ):
        s = make_strategy(
            name,
            step_m=25.0,
            n_candidates=16,
            obs_radius_m=2.5,
            lane_spacing_m=200.0,
            replan_m=300.0,
            goal_block_m=200.0,
            goal_len_m=400.0,
            seed=0,
        )
        assert isinstance(s, cls)
        assert s.name == name

    world = _make_toy_world(h=20, w=20, cell_m=5.0)
    cl = fit_feature_clusters(world.features, world.valid, K=4, seed=0, n_init=4)
    n0, p0 = cluster_coverage_metrics(cl, np.zeros((20, 20), dtype=bool))
    assert n0 == 0 and p0 == 0.0
    n_all, p_all = cluster_coverage_metrics(cl, world.valid)
    assert n_all == 4 and np.isclose(p_all, 1.0, atol=1e-12)
