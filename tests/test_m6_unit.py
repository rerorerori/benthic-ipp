"""Unit tests for M6 non-myopic rollout planner and spread metrics (T5r.1-T5r.4, T5r.6).

CPU-only, synthetic worlds, runs in seconds.

# docs/specs/06-rollout.md, Sec. 7
"""

from __future__ import annotations

import numpy as np
import pytest

from benthic.analysis.spread import compute_trajectory_spread_metrics
from benthic.ipp.loop import run_mission
from benthic.ipp.reference_model import BootstrapLogistic
from benthic.ipp.rollout import RolloutHybridStrategy, cheap_belief_update
from benthic.ipp.strategies import (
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


def test_t5r1_g1_d1_bit_identical_synthetic_five_seeds() -> None:
    """T5r.1 (synthetic): G=1, D=1 rollout_hybrid is bit-identical to thesis_hybrid on 5 seeds."""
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
        s_roll = RolloutHybridStrategy(
            step_m=10.0,
            n_candidates=16,
            obs_radius_m=2.5,
            replan_m=50.0,
            goal_block_m=40.0,
            goal_len_m=80.0,
            seed=seed,
            n_goal_candidates=1,
            depth=1,
            gamma=1.0,
            n_label_samples=0,
        )
        m_base = BootstrapLogistic(n_classes=3, n_members=3, seed=seed)
        m_roll = BootstrapLogistic(n_classes=3, n_members=3, seed=seed)

        res_base = run_mission(
            world=world,
            strategy=s_base,
            model=m_base,
            budget_m=300.0,
            init_transect_m=30.0,
            obs_radius_m=2.5,
            refit_every_m=100.0,
            n_samples=6,
            batch_size=512,
            seed=seed,
            exact_refit=True,
        )
        res_roll = run_mission(
            world=world,
            strategy=s_roll,
            model=m_roll,
            budget_m=300.0,
            init_transect_m=30.0,
            obs_radius_m=2.5,
            refit_every_m=100.0,
            n_samples=6,
            batch_size=512,
            seed=seed,
            exact_refit=True,
        )

        assert np.array_equal(res_roll.waypoints, res_base.waypoints)
        assert np.array_equal(res_roll.observed_mask, res_base.observed_mask)
        for col in res_base.curve.columns:
            a = res_roll.curve[col].to_numpy()
            b = res_base.curve[col].to_numpy()
            assert np.array_equal(a, b, equal_nan=True), f"seed={seed} mismatch on col={col}"


@pytest.mark.parametrize("n_label_samples", [0, 4])
def test_t5r2_rollout_does_not_mutate_real_mask_or_visited(n_label_samples: int) -> None:
    """T5r.2: Rollout simulation leaves real observed_mask and _visited_blocks untouched."""
    world = _make_toy_world(h=30, w=30, cell_m=5.0)
    probs = np.full((world.height, world.width, 3), 1.0 / 3.0, dtype=np.float64)
    belief = build_belief_from_probs(probs, world.valid)

    state = make_initial_state(start=(25.0, 25.0), budget_m=500.0, world=world)
    state.observed_mask[2:6, 2:6] = True
    strat = RolloutHybridStrategy(
        step_m=10.0,
        n_candidates=16,
        obs_radius_m=2.5,
        replan_m=50.0,
        goal_block_m=50.0,
        goal_len_m=100.0,
        seed=7,
        n_goal_candidates=6,
        depth=3,
        gamma=1.0,
        n_label_samples=n_label_samples,
    )
    strat._visited_blocks.add((0, 0))

    mask_before = state.observed_mask.copy()
    visited_before = set(strat._visited_blocks)

    _ = strat.select_global_goal(state, world, belief)

    assert np.array_equal(state.observed_mask, mask_before)
    assert strat._visited_blocks == visited_before


def test_t5r3_toy_world_d3_chooses_far_corridor_d1_chooses_near() -> None:
    """T5r.3: Toy world where D=1 chooses near dead-end block and D=3 chooses far chain."""
    # 5x5 blocks of 100 m each (500 m x 500 m, cell_m=5 m -> 100x100 grid, block_px=20).
    # Vehicle starts at (200 m, 250 m), replan_m = 100 m.
    # - Near small high-entropy dead-end to the WEST in block (2, 1) [center (150, 250), dist 50 m]:
    #   going west collects this small patch immediately in Segment 1 (good for D=1),
    #   but leaves the vehicle far from the eastern chain.
    # - Farther large high-entropy corridor to the EAST:
    #   block (2, 3) [center (350, 250), dist 150 m] -> block (2, 4) [center (450, 250)]
    #   -> block (1, 4) [center (450, 150)].
    #   At D=1 (100 m), heading east only reaches x=300 (just entering block (2, 3)),
    #   so D=1 prefers the near western patch (2, 1).
    #   At D=3 (300 m), heading east sweeps through (2, 3) -> (2, 4) -> (1, 4),
    #   far exceeding the western dead-end.
    h, w, cell_m = 100, 100, 5.0
    valid = np.ones((h, w), dtype=bool)
    labels = np.zeros((h, w), dtype=np.int64)
    feats = np.zeros((h, w, 2), dtype=np.float64)
    world = World(labels=labels, features=feats, cell_m=cell_m, valid=valid, n_classes=3)

    probs = np.tile(np.array([0.998, 0.001, 0.001], dtype=np.float64), (h, w, 1))
    # Near small patch directly along [250->150] in block (2, 1) [rows 40:60, cols 20:40]
    probs[45:55, 28:40] = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    # Far eastern corridor: blocks (2, 3), (2, 4), (1, 4), starting past x=335 m
    # so D=1 (100 m from x=250 -> x=350) barely clips it, while D=3 (300 m) sweeps all 3.
    probs[40:60, 67:100] = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    probs[20:40, 80:100] = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    belief = build_belief_from_probs(probs, valid)
    state = make_initial_state(start=(250.0, 250.0), budget_m=1000.0, world=world)

    s_d1 = RolloutHybridStrategy(
        step_m=10.0,
        n_candidates=16,
        obs_radius_m=5.0,
        replan_m=100.0,
        goal_block_m=100.0,
        goal_len_m=400.0,
        seed=0,
        n_goal_candidates=12,
        depth=1,
        gamma=1.0,
        n_label_samples=0,
    )
    s_d3 = RolloutHybridStrategy(
        step_m=10.0,
        n_candidates=16,
        obs_radius_m=5.0,
        replan_m=100.0,
        goal_block_m=100.0,
        goal_len_m=400.0,
        seed=0,
        n_goal_candidates=12,
        depth=3,
        gamma=1.0,
        n_label_samples=0,
    )

    _ = s_d1.select_global_goal(state, world, belief)
    _ = s_d3.select_global_goal(state, world, belief)

    assert s_d1._current_goal_block == (2, 1), f"D=1 chose {s_d1._current_goal_block}"
    assert s_d3._current_goal_block in {(2, 3), (2, 4), (1, 4)}, (
        f"D=3 chose {s_d3._current_goal_block}"
    )
    assert s_d3._current_goal_block != s_d1._current_goal_block


def test_t5r4_cheap_belief_update_identities() -> None:
    """T5r.4: eta=0 or k=0 leaves belief unchanged; eta=0.5 & k=1 gives 0.5*p + 0.5*onehot."""
    probs = np.array(
        [
            [0.2, 0.5, 0.3],
            [0.7, 0.2, 0.1],
            [0.1, 0.1, 0.8],
        ],
        dtype=np.float64,
    )
    feats = np.array(
        [
            [0.0, 0.0],
            [1000.0, 1000.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    obs_idx = np.array([0], dtype=np.int64)
    y_samp = np.array([2], dtype=np.int64)

    # eta_max = 0 -> exact no-op
    p_eta0 = cheap_belief_update(probs, feats, obs_idx, y_samp, lengthscale=1.0, eta_max=0.0)
    assert np.array_equal(p_eta0, probs)

    # k == 0 for cell 1 (distance 1000*sqrt(2), lengthscale 1.0 -> exp(-1e6) == 0.0),
    # k == 1 for cells 0 and 2 (distance 0 -> eta == 0.5)
    p_upd = cheap_belief_update(probs, feats, obs_idx, y_samp, lengthscale=1.0, eta_max=0.5)
    onehot_2 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    assert np.allclose(p_upd[0], 0.5 * probs[0] + 0.5 * onehot_2, atol=1e-15)
    assert np.allclose(p_upd[2], 0.5 * probs[2] + 0.5 * onehot_2, atol=1e-15)
    assert np.allclose(p_upd[1], probs[1], atol=1e-15)
    assert np.allclose(p_upd.sum(axis=1), 1.0, atol=1e-15)


def test_t5r6_equal_horizon_all_candidates() -> None:
    """T5r.6: Every rollout candidate simulates total distance L_h = D * replan_m."""
    world = _make_toy_world(h=100, w=100, cell_m=5.0)  # 500 m x 500 m
    probs = np.full((world.height, world.width, 3), 1.0 / 3.0, dtype=np.float64)
    belief = build_belief_from_probs(probs, world.valid)
    state = make_initial_state(start=(250.0, 250.0), budget_m=2000.0, world=world)

    for depth in (1, 3):
        replan_m = 100.0
        strat = RolloutHybridStrategy(
            step_m=10.0,
            n_candidates=16,
            obs_radius_m=2.5,
            replan_m=replan_m,
            goal_block_m=100.0,
            goal_len_m=200.0,
            seed=0,
            n_goal_candidates=12,
            depth=depth,
            gamma=1.0,
            n_label_samples=0,
        )
        _ = strat.select_global_goal(state, world, belief)
        expected_lh = depth * replan_m
        assert len(strat.last_candidate_sim_stats) == 12
        for st in strat.last_candidate_sim_stats:
            if st["clipped_short"]:
                assert st["sim_dist_m"] <= expected_lh + 1e-6
            else:
                assert st["sim_dist_m"] == pytest.approx(expected_lh, abs=1e-6)


def test_make_strategy_rollout_variants_and_spread_metrics() -> None:
    """Factory creates all 3 M6 strategies and spread metrics distinguish straight vs backtrack."""
    for name, exp_d, exp_l in (
        ("rollout_hybrid", 3, 0),
        ("rollout_hybrid_d1", 1, 0),
        ("rollout_hybrid_lab", 3, 4),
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
        assert isinstance(s, RolloutHybridStrategy)
        assert s.name == name
        assert s.depth == exp_d
        assert s.n_label_samples == exp_l

    # Straight non-crossing path: 0% revisits
    mask = np.ones((200, 200), dtype=bool)
    wps_straight = np.array([[50.0 + 25.0 * i, 50.0] for i in range(21)], dtype=np.float64)
    m_straight = compute_trajectory_spread_metrics(wps_straight, mask, [500.0])
    assert m_straight[500]["revisit_step_frac"] == 0.0
    assert m_straight[500]["n_blocks_obs"] >= 3

    # Backtracking path over same line: > 0% revisits
    wps_back = np.vstack([wps_straight, wps_straight[-2::-1]])
    m_back = compute_trajectory_spread_metrics(wps_back, mask, [1000.0])
    assert m_back[1000]["revisit_step_frac"] > 0.3
