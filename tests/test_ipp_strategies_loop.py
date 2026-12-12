"""Tests for M4 IPP strategies and simulation loop (T4.1, T4.2, T4.4, T4.6, T4.7, T4.8)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from benthic.ipp.loop import run_mission
from benthic.ipp.reference_model import BootstrapLogistic
from benthic.ipp.strategies import (
    STRATEGY_NAMES,
    BALDGreedyStrategy,
    EntropyGreedyStrategy,
    LawnmowerStrategy,
    ThesisHybridStrategy,
    build_belief_from_probs,
    make_strategy,
)
from benthic.ipp.vehicle import BUDGET_EPS, make_initial_state, step_vehicle
from benthic.ipp.world import World, make_synthetic_world


def _small_world(seed: int = 7, h: int = 32, w: int = 32) -> World:
    return make_synthetic_world(
        H=h,
        W=w,
        K=3,
        D=5,
        corr_len_m=25.0,
        class_props=[0.5, 0.3, 0.2],
        feature_noise=0.9,
        cell_m=5.0,
        seed=seed,
    )


def test_t4_1_lawnmower_full_coverage_and_lane_spacing() -> None:
    """T4.1: Lawnmower covers 100% of HxW cells with exact lane_spacing_m and path <= budget."""
    cell_m = 5.0
    lane_spacing_m = 5.0
    obs_radius_m = cell_m / 2.0
    world = _small_world(seed=1, h=10, w=10)
    # 10 lanes x 45m + 9 turns x 5m = 495m from corner; start near corner -> 520m suffices
    budget_m = 550.0
    state = make_initial_state(start=(2.5, 2.5), budget_m=budget_m, world=world)
    strat = LawnmowerStrategy(
        lane_spacing_m=lane_spacing_m,
        step_m=15.0,
        obs_radius_m=obs_radius_m,
    )

    for _ in range(200):
        if state.remaining_budget_m <= BUDGET_EPS:
            break
        wp = strat.next_waypoint(state, world, belief=None)
        step_vehicle(state, wp, world, obs_radius_m=obs_radius_m)

    assert state.n_observed == world.height * world.width
    assert state.total_distance_m <= budget_m + BUDGET_EPS

    # Check consecutive horizontal lane spacing == lane_spacing_m
    verts = strat.planned_vertices
    # Every pair (verts[2*i], verts[2*i + 1]) is one horizontal lane
    lane_ys = [verts[2 * i][1] for i in range(len(verts) // 2)]
    spacings = np.abs(np.diff(lane_ys))
    np.testing.assert_allclose(spacings, lane_spacing_m, atol=1e-9)


@pytest.mark.parametrize("strategy_name", STRATEGY_NAMES)
def test_t4_2_budget_enforcement_all_strategies(strategy_name: str) -> None:
    """T4.2: All five strategies obey total_dist <= budget_m and truncate final segment cleanly."""
    world = _small_world(seed=13, h=32, w=32)
    budget_m = 300.0
    step_m = 20.0
    strat = make_strategy(
        strategy_name,
        step_m=step_m,
        n_candidates=12,
        obs_radius_m=2.5,
        lane_spacing_m=20.0,
        replan_m=60.0,
        goal_block_m=40.0,
        goal_len_m=80.0,
        seed=0,
    )
    model = BootstrapLogistic(n_classes=world.n_classes, n_members=6, seed=0)
    res = run_mission(
        world=world,
        strategy=strat,
        model=model,
        budget_m=budget_m,
        init_transect_m=40.0,
        obs_radius_m=2.5,
        refit_every_m=60.0,
        n_samples=6,
        batch_size=512,
        seed=0,
    )
    final_dist = float(res.curve["dist_m"].iloc[-1])
    assert final_dist <= budget_m + BUDGET_EPS
    assert (budget_m - final_dist) < step_m


def test_t4_4_reproducibility_and_shared_initial_transect() -> None:
    """T4.4: Same seed -> identical trajectory/curve; different seed -> different random path."""
    world = _small_world(seed=21, h=32, w=32)
    common_kwargs = dict(
        budget_m=220.0,
        init_transect_m=45.0,
        obs_radius_m=2.5,
        refit_every_m=55.0,
        n_samples=6,
        batch_size=512,
    )

    def _run(name: str, seed: int):
        strat = make_strategy(
            name,
            step_m=15.0,
            n_candidates=12,
            obs_radius_m=2.5,
            lane_spacing_m=20.0,
            replan_m=60.0,
            goal_block_m=40.0,
            goal_len_m=80.0,
            seed=seed,
        )
        model = BootstrapLogistic(n_classes=world.n_classes, n_members=6, seed=seed)
        return run_mission(world, strat, model, seed=seed, **common_kwargs)

    # Same seed -> identical path and curve
    for name in ("random", "entropy_greedy", "bald_greedy", "thesis_hybrid"):
        r1 = _run(name, seed=5)
        r2 = _run(name, seed=5)
        np.testing.assert_allclose(r1.waypoints, r2.waypoints, atol=0.0)
        np.testing.assert_allclose(r1.curve.to_numpy(), r2.curve.to_numpy(), equal_nan=True)

    # Different seeds -> different trajectory for random
    rr0 = _run("random", seed=0)
    rr1 = _run("random", seed=1)
    assert rr0.waypoints.shape != rr1.waypoints.shape or not np.allclose(
        rr0.waypoints, rr1.waypoints
    )

    # All five strategies share the exact same initial transect & first curve row for the same seed
    first_rows = {}
    first_two_wps = {}
    for name in STRATEGY_NAMES:
        res = _run(name, seed=4)
        first_rows[name] = res.curve.iloc[0].to_numpy(dtype=np.float64)
        first_two_wps[name] = res.waypoints[:2]

    ref_row = first_rows["lawnmower"]
    ref_wps = first_two_wps["lawnmower"]
    for name in STRATEGY_NAMES[1:]:
        np.testing.assert_allclose(first_two_wps[name], ref_wps, atol=1e-12)
        np.testing.assert_allclose(first_rows[name], ref_row, atol=1e-12, equal_nan=True)


def test_t4_6_utility_orientation_east_uncertainty() -> None:
    """T4.6: With uncertainty strictly in the east half, adaptive planners move/target east."""
    h, w, k, s = 20, 20, 3, 4
    world = _small_world(seed=3, h=h, w=w)

    # West half (c < 10): certain [1, 0, 0] across all samples -> H=0, MI=0
    # East half (c >= 10): disagreeing samples -> H>0, MI>0
    samples = np.zeros((s, h, w, k), dtype=np.float64)
    samples[:, :, : w // 2, 0] = 1.0
    east_member_probs = np.array(
        [
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.05, 0.05, 0.90],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        ],
        dtype=np.float64,
    )
    for m in range(s):
        samples[m, :, w // 2 :, :] = east_member_probs[m]
    mean_probs = np.mean(samples, axis=0)
    belief = build_belief_from_probs(mean_probs, world.valid, probs_samples=samples)

    # Sanity check on fake belief: west has 0 uncertainty, east has positive H and MI
    assert float(np.max(belief.entropy[:, : w // 2])) == 0.0
    assert float(np.max(belief.mutual_info[:, : w // 2])) == 0.0
    assert float(np.min(belief.entropy[:, w // 2 :])) > 0.5
    assert float(np.min(belief.mutual_info[:, w // 2 :])) > 0.2

    mid_x = 0.5 * world.width_m
    mid_y = 0.5 * world.height_m
    state = make_initial_state(start=(mid_x, mid_y), budget_m=200.0, world=world)

    ent_strat = EntropyGreedyStrategy(step_m=15.0, n_candidates=16, obs_radius_m=2.5, seed=0)
    ent_wp = ent_strat.next_waypoint(state, world, belief)
    assert ent_wp[0] > mid_x, f"entropy_greedy should move east (> {mid_x}), got {ent_wp}"

    bald_strat = BALDGreedyStrategy(step_m=15.0, n_candidates=16, obs_radius_m=2.5, seed=0)
    bald_wp = bald_strat.next_waypoint(state, world, belief)
    assert bald_wp[0] > mid_x, f"bald_greedy should move east (> {mid_x}), got {bald_wp}"

    thesis_strat = ThesisHybridStrategy(
        step_m=15.0,
        n_candidates=16,
        obs_radius_m=2.5,
        replan_m=50.0,
        goal_block_m=25.0,
        goal_len_m=80.0,
        seed=0,
    )
    thesis_wp = thesis_strat.next_waypoint(state, world, belief)
    assert thesis_strat.current_goal is not None
    assert thesis_strat.current_goal[0] > mid_x, (
        f"thesis_hybrid global goal should lie in east half (> {mid_x}), "
        f"got {thesis_strat.current_goal}"
    )
    assert thesis_wp[0] > mid_x, f"thesis_hybrid step should move east (> {mid_x}), got {thesis_wp}"


def test_strategies_do_not_read_ground_truth_labels() -> None:
    """AG-05 Step 4: Shuffling/permuting world.labels leaves all strategy decisions identical."""
    world_orig = _small_world(seed=42, h=24, w=24)
    shuffled_labels = (world_orig.labels + 1) % world_orig.n_classes
    world_shuffled = World(
        labels=shuffled_labels,
        features=world_orig.features,
        cell_m=world_orig.cell_m,
        valid=world_orig.valid,
        n_classes=world_orig.n_classes,
    )

    # Non-uniform belief independent of labels
    rng = np.random.default_rng(77)
    raw = rng.dirichlet([0.8, 0.8, 0.8], size=(4, world_orig.height, world_orig.width))
    belief = build_belief_from_probs(np.mean(raw, axis=0), world_orig.valid, probs_samples=raw)

    state = make_initial_state(start=(60.0, 60.0), budget_m=200.0, world=world_orig)
    for name in STRATEGY_NAMES:
        s1 = make_strategy(
            name,
            step_m=15.0,
            n_candidates=16,
            obs_radius_m=2.5,
            lane_spacing_m=20.0,
            replan_m=50.0,
            goal_block_m=30.0,
            goal_len_m=80.0,
            seed=9,
        )
        s2 = make_strategy(
            name,
            step_m=15.0,
            n_candidates=16,
            obs_radius_m=2.5,
            lane_spacing_m=20.0,
            replan_m=50.0,
            goal_block_m=30.0,
            goal_len_m=80.0,
            seed=9,
        )
        wp1 = s1.next_waypoint(state, world_orig, belief)
        wp2 = s2.next_waypoint(state, world_shuffled, belief)
        assert wp1 == wp2, f"Strategy {name} changed decision when ground-truth labels changed!"


def test_t4_7_bounds_and_valid_mask_enforcement() -> None:
    """T4.7: No waypoint leaves world bounds; observed cells stay strictly inside world.valid."""
    base = _small_world(seed=17, h=24, w=24)
    valid = base.valid.copy()
    valid[:3, :] = False
    valid[10:15, 10:15] = False
    world = World(
        labels=base.labels,
        features=base.features,
        cell_m=base.cell_m,
        valid=valid,
        n_classes=base.n_classes,
    )

    for name in STRATEGY_NAMES:
        strat = make_strategy(
            name,
            step_m=20.0,
            n_candidates=16,
            obs_radius_m=2.5,
            lane_spacing_m=20.0,
            replan_m=60.0,
            goal_block_m=30.0,
            goal_len_m=80.0,
            seed=2,
        )
        model = BootstrapLogistic(n_classes=world.n_classes, n_members=6, seed=2)
        res = run_mission(
            world=world,
            strategy=strat,
            model=model,
            budget_m=250.0,
            init_transect_m=30.0,
            obs_radius_m=2.5,
            refit_every_m=50.0,
            n_samples=6,
            batch_size=256,
            seed=2,
        )
        assert np.all(res.waypoints[:, 0] >= 0.0)
        assert np.all(res.waypoints[:, 0] <= world.width_m)
        assert np.all(res.waypoints[:, 1] >= 0.0)
        assert np.all(res.waypoints[:, 1] <= world.height_m)
        assert np.all(world.valid[res.observed_mask])


def test_t4_8_end_to_end_64x64_and_resume(tmp_path: Path) -> None:
    """T4.8: 64x64 world, 5 strategies x 2 seeds < 60s, valid curve.csv schema, and resume."""
    t0 = time.perf_counter()
    world = _small_world(seed=101, h=64, w=64)
    expected_cols = {
        "dist_m",
        "n_obs",
        "acc",
        "macro_f1",
        "nll",
        "brier",
        "ece",
        "acc_unobs",
        "nll_unobs",
    }

    for name in STRATEGY_NAMES:
        for seed in (0, 1):
            strat = make_strategy(
                name,
                step_m=20.0,
                n_candidates=16,
                obs_radius_m=2.5,
                lane_spacing_m=30.0,
                replan_m=80.0,
                goal_block_m=50.0,
                goal_len_m=120.0,
                seed=seed,
            )
            model = BootstrapLogistic(n_classes=world.n_classes, n_members=8, seed=seed)
            res = run_mission(
                world=world,
                strategy=strat,
                model=model,
                budget_m=600.0,
                init_transect_m=60.0,
                obs_radius_m=2.5,
                refit_every_m=100.0,
                n_samples=8,
                batch_size=1024,
                seed=seed,
                output_dir=tmp_path,
                exp_name="t4_8_e2e",
                config_snapshot={"seed": seed, "strategy": name},
            )
            assert res.skipped is False
            assert res.run_dir is not None
            assert (res.run_dir / "curve.csv").exists()
            assert (res.run_dir / "trajectory.npz").exists()
            assert (res.run_dir / "config.yaml").exists()
            assert expected_cols.issubset(set(res.curve.columns))

            dists = res.curve["dist_m"].to_numpy(dtype=np.float64)
            n_obs = res.curve["n_obs"].to_numpy(dtype=np.int64)
            assert dists.size >= 3
            assert np.all(np.diff(dists) > 0.0), f"dist_m not strictly increasing: {dists}"
            assert np.all(np.diff(n_obs) >= 0), f"n_obs decreased: {n_obs}"
            assert n_obs[-1] > n_obs[0]

    elapsed = time.perf_counter() - t0
    assert elapsed < 60.0, f"T4.8 exceeded 60s budget: {elapsed:.2f}s"

    # Resume check: re-running an existing run skips execution and returns identical curve
    strat_resume = make_strategy(
        "entropy_greedy",
        step_m=20.0,
        n_candidates=16,
        obs_radius_m=2.5,
        lane_spacing_m=30.0,
        replan_m=80.0,
        goal_block_m=50.0,
        goal_len_m=120.0,
        seed=0,
    )
    model_resume = BootstrapLogistic(n_classes=world.n_classes, n_members=8, seed=0)
    res_resume = run_mission(
        world=world,
        strategy=strat_resume,
        model=model_resume,
        budget_m=600.0,
        init_transect_m=60.0,
        obs_radius_m=2.5,
        refit_every_m=100.0,
        n_samples=8,
        batch_size=1024,
        seed=0,
        output_dir=tmp_path,
        exp_name="t4_8_e2e",
    )
    assert res_resume.skipped is True
    assert len(res_resume.curve) >= 3


def test_viz_ipp_demo_requires_synthetic_world_title() -> None:
    """Viz helper enforces 'synthetic world' in figure title and returns a Figure."""
    from matplotlib.figure import Figure

    from benthic.viz.ipp import plot_ipp_demo

    world = _small_world(seed=5, h=16, w=16)
    strat = make_strategy(
        "random",
        step_m=15.0,
        n_candidates=8,
        obs_radius_m=2.5,
        lane_spacing_m=20.0,
        replan_m=50.0,
        goal_block_m=30.0,
        goal_len_m=80.0,
        seed=0,
    )
    model = BootstrapLogistic(n_classes=world.n_classes, n_members=4, seed=0)
    res = run_mission(
        world=world,
        strategy=strat,
        model=model,
        budget_m=120.0,
        init_transect_m=30.0,
        obs_radius_m=2.5,
        refit_every_m=45.0,
        n_samples=4,
        batch_size=256,
        seed=0,
    )
    with pytest.raises(ValueError, match="synthetic world"):
        plot_ipp_demo(
            world,
            {"random": res.waypoints},
            {"random": [res.curve]},
            title="Bad Title",
        )

    fig = plot_ipp_demo(
        world,
        {"random": res.waypoints},
        {"random": [res.curve]},
        title="Demo — synthetic world",
    )
    assert isinstance(fig, Figure)

