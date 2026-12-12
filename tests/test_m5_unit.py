"""Synthetic CPU unit tests for M5 real-data IPP experiments (T5.2-T5.6).

All expected values are derived analytically / by hand (docs/specs/05-experiments.md §8).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import wilcoxon

from benthic.experiments.m5.analysis import (
    aggregate_window_means,
    bootstrap_ci,
    holm_bonferroni,
    paired_wilcoxon_exact,
)
from benthic.experiments.m5.models import make_model
from benthic.experiments.m5.windows import select_windows_from_arrays
from benthic.ipp.loop import run_mission
from benthic.ipp.strategies import (
    _build_lawnmower_vertices,
    budget_matched_lane_spacing,
    make_strategy,
)
from benthic.ipp.world import make_synthetic_world


def _polyline_length(start: tuple[float, float], vertices: list[tuple[float, float]]) -> float:
    pts = [start, *vertices]
    total = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:], strict=True):
        total += float(np.hypot(x1 - x0, y1 - y0))
    return total


# ---------------------------------------------------------------------------
# T5.2 (synthetic): Window selection criteria, non-overlap, determinism, split
# ---------------------------------------------------------------------------
def test_t5_2_window_selection_synthetic() -> None:
    """T5.2: Analytical eligibility, non-overlap, seed determinism, and pilot/eval disjointness."""
    # 60 x 60 grid, window 20 x 20, stride 20 -> 3x3 = 9 candidate windows.
    # Make (0,0), (0,20), (20,0), (20,20) eligible (>=90% valid, >=5% per class),
    # (0,40) fail valid_frac (<0.90), and (20,40) fail class 2 share (<0.05).
    h, w = 60, 60
    win = 20
    valid = np.ones((h, w), dtype=bool)
    labels = np.zeros((h, w), dtype=np.int64)

    # Fill every 20x20 block with 50% class 0 (200 px), 30% class 1 (120 px), 20% class 2 (80 px)
    for r0 in range(0, h, win):
        for c0 in range(0, w, win):
            blk = np.zeros(win * win, dtype=np.int64)
            blk[200:320] = 1
            blk[320:400] = 2
            labels[r0 : r0 + win, c0 : c0 + win] = blk.reshape(win, win)

    # Invalidate 41/400 pixels in (0, 40) -> valid_frac = 359/400 = 0.8975 < 0.90
    valid[0:2, 40:60] = False
    valid[2, 40] = False

    # Reduce class 2 in (20, 40) to 19/400 = 0.0475 < 0.05
    blk_low = np.zeros(win * win, dtype=np.int64)
    blk_low[200:381] = 1
    blk_low[381:400] = 2
    labels[20:40, 40:60] = blk_low.reshape(win, win)

    # Make row 40..60 invalid so exactly 4 windows are eligible
    valid[40:60, :] = False

    df1 = select_windows_from_arrays(
        valid=valid,
        labels=labels,
        block_name="synth",
        win_px=win,
        stride_px=10,  # finer stride to also verify non-overlap rejection
        min_valid_frac=0.90,
        min_class_frac=0.05,
        n_pilot=1,
        n_eval=2,
        n_classes=3,
        seed=42,
    )
    df2 = select_windows_from_arrays(
        valid=valid,
        labels=labels,
        block_name="synth",
        win_px=win,
        stride_px=10,
        min_valid_frac=0.90,
        min_class_frac=0.05,
        n_pilot=1,
        n_eval=2,
        n_classes=3,
        seed=42,
    )
    assert df1.equals(df2), "Same window_seed must produce identical windows."
    assert len(df1) == 3
    assert int((df1["role"] == "pilot").sum()) == 1
    assert int((df1["role"] == "eval").sum()) == 2

    # Verify criteria & pairwise non-overlap
    boxes: list[tuple[int, int, int, int]] = []
    for row in df1.itertuples(index=False):
        assert row.valid_frac >= 0.90
        assert row.p0 >= 0.05 and row.p1 >= 0.05 and row.p2 >= 0.05
        # Neither rejected region should be selected
        assert not (row.row0 == 0 and row.col0 == 40)
        assert not (row.row0 == 20 and row.col0 == 40)
        box = (int(row.row0), int(row.col0), int(row.h), int(row.w))
        for r0, c0, bh, bw in boxes:
            overlap_r = (box[0] < r0 + bh) and (r0 < box[0] + box[2])
            overlap_c = (box[1] < c0 + bw) and (c0 < box[1] + box[3])
            assert not (overlap_r and overlap_c), (
                f"Overlapping windows: {box} vs {(r0, c0, bh, bw)}"
            )
        boxes.append(box)


# ---------------------------------------------------------------------------
# T5.3: Budget-matched lane spacing for {4000, 5500, 8000} m on 200x200 world
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("budget_m", [4000.0, 5500.0, 8000.0])
def test_t5_3_budget_matched_lane_spacing(budget_m: float) -> None:
    """T5.3: Full sweep <= remaining_m, 0.95*spacing exceeds remaining_m, reaches opposite edge."""
    world = make_synthetic_world(
        H=200,
        W=200,
        K=3,
        D=4,
        corr_len_m=40.0,
        class_props=[0.5, 0.3, 0.2],
        feature_noise=0.5,
        cell_m=5.0,
        seed=0,
    )
    obs_radius_m = 2.5
    init_transect_m = 200.0
    remaining_m = budget_m - init_transect_m
    start_xy = (250.0, 300.0)

    spacing = budget_matched_lane_spacing(
        world=world,
        start_xy=start_xy,
        remaining_m=remaining_m,
        obs_radius_m=obs_radius_m,
        tol_m=1.0,
    )
    verts = _build_lawnmower_vertices(
        start=start_xy,
        world=world,
        lane_spacing_m=spacing,
        obs_radius_m=obs_radius_m,
    )
    path_len = _polyline_length(start_xy, verts)
    assert path_len <= remaining_m + 1e-6

    # Tightening spacing by 5% must exceed remaining budget (minimal spacing property)
    verts_tight = _build_lawnmower_vertices(
        start=start_xy,
        world=world,
        lane_spacing_m=0.95 * spacing,
        obs_radius_m=obs_radius_m,
    )
    tight_len = _polyline_length(start_xy, verts_tight)
    assert tight_len > remaining_m

    # Coverage: last lane reaches the opposite vertical boundary (within margin)
    y_first = verts[0][1]
    y_last = verts[-1][1]
    assert abs(y_last - y_first) >= world.height_m - 2.0 * obs_radius_m - 1e-6


# ---------------------------------------------------------------------------
# T5.4: Model factory (GP and DeepEnsemble) including single-class safety
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_type", ["gp", "ensemble"])
def test_t5_4_model_factory_single_class_safe(model_type: str) -> None:
    """T5.4: make_model(cfg, seed) conforms to ProbClassifier and returns (N, 3) on 1-class data."""
    cfg = {
        "n_classes": 3,
        "gp": {
            "n_inducing": 16,
            "epochs": 5,
            "lr": 5e-2,
            "train_batch_size": 32,
            "n_mc_samples": 8,
            "num_likelihood_samples": 4,
            "learn_inducing_locations": True,
            "kmeans_n_init": 1,
            "batch_size": 128,
            "device": "cpu",
        },
        "ensemble": {
            "n_members": 3,
            "hidden_dims": [16, 16],
            "epochs": 5,
            "lr": 1e-2,
            "weight_decay": 5.0,
            "train_batch_size": 32,
            "batch_size": 128,
            "device": "cpu",
        },
    }
    rng = np.random.default_rng(7)
    x_tr = rng.standard_normal((24, 5))
    y_tr = np.zeros(24, dtype=np.int64)  # single class only
    x_te = rng.standard_normal((10, 5))

    model = make_model(model_type, cfg, seed=11)
    model.fit(x_tr, y_tr)
    probs = model.predict_proba(x_te)
    samples = model.predict_proba_samples(x_te, n_samples=4)

    assert probs.shape == (10, 3)
    assert samples.shape == (4, 10, 3)
    assert np.all(np.isfinite(probs)) and np.all(np.isfinite(samples))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(samples.sum(axis=2), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# T5.5: Nested-budget exactness with exact_refit=True
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "strategy_name", ["random", "entropy_greedy", "bald_greedy", "thesis_hybrid"]
)
def test_t5_5_nested_budget_exact_refit(strategy_name: str) -> None:
    """T5.5: B_max run at dist_m=B matches standalone B run (1e-9) and refits at exact k*refit."""
    world = make_synthetic_world(
        H=40,
        W=40,
        K=3,
        D=4,
        corr_len_m=30.0,
        class_props=[0.4, 0.35, 0.25],
        feature_noise=0.4,
        cell_m=5.0,
        seed=5,
    )
    model_cfg = {
        "n_classes": 3,
        "ensemble": {
            "n_members": 2,
            "hidden_dims": [16],
            "epochs": 8,
            "lr": 1e-2,
            "weight_decay": 1.0,
            "train_batch_size": 64,
            "batch_size": 256,
            "device": "cpu",
        },
    }
    refit_every_m = 100.0
    b_short = 200.0
    b_max = 300.0
    init_m = 50.0
    seed = 3

    def _run(budget_m: float):
        strat = make_strategy(
            strategy_name,
            step_m=17.0,  # deliberately non-divisor of refit_every_m=100
            n_candidates=8,
            obs_radius_m=2.5,
            lane_spacing_m=40.0,
            replan_m=60.0,
            goal_block_m=50.0,
            goal_len_m=100.0,
            seed=seed,
        )
        model = make_model("ensemble", model_cfg, seed=seed)
        return run_mission(
            world=world,
            strategy=strat,
            model=model,
            budget_m=budget_m,
            init_transect_m=init_m,
            obs_radius_m=2.5,
            refit_every_m=refit_every_m,
            n_samples=4,
            batch_size=256,
            seed=seed,
            exact_refit=True,
        )

    res_short = _run(b_short)
    res_max = _run(b_max)

    # Check exact k * refit_every_m timestamps after initial transect
    dists_max = res_max.curve["dist_m"].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(
        dists_max, np.array([50.0, 100.0, 200.0, 300.0]), atol=1e-9, rtol=0.0
    )

    dists_short = res_short.curve["dist_m"].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(dists_short, np.array([50.0, 100.0, 200.0]), atol=1e-9, rtol=0.0)

    # Row at dist_m = B_short in B_max run must match last row of B_short run within 1e-9
    row_from_max = res_max.curve.loc[np.isclose(dists_max, b_short, atol=1e-9)].iloc[0]
    row_short = res_short.curve.iloc[-1]
    for col in ("dist_m", "n_obs", "acc", "macro_f1", "nll", "brier", "ece", "nll_unobs"):
        assert float(row_from_max[col]) == pytest.approx(float(row_short[col]), abs=1e-9, rel=0.0)


# ---------------------------------------------------------------------------
# T5.6: Statistical analysis (window mean, exact Wilcoxon, Holm, bootstrap CI)
# ---------------------------------------------------------------------------
def test_t5_6_statistics_analytical() -> None:
    """T5.6: Seed->window averaging, exact Wilcoxon p, Holm adjustment, and seeded bootstrap CI."""
    # 1. Seed -> window averaging: 2 windows x 3 seeds
    import pandas as pd

    raw = pd.DataFrame(
        [
            {"window_id": "w0", "seed": 0, "nll": 0.4},
            {"window_id": "w0", "seed": 1, "nll": 0.5},
            {"window_id": "w0", "seed": 2, "nll": 0.6},
            {"window_id": "w1", "seed": 0, "nll": 0.8},
            {"window_id": "w1", "seed": 1, "nll": 0.9},
            {"window_id": "w1", "seed": 2, "nll": 1.0},
        ]
    )
    win_means = aggregate_window_means(raw, group_cols=["window_id"], value_cols=["nll"])
    got = win_means.set_index("window_id")["nll"]
    assert float(got["w0"]) == pytest.approx(0.5, abs=1e-12)
    assert float(got["w1"]) == pytest.approx(0.9, abs=1e-12)

    # 2. Exact two-sided Wilcoxon on 10 strictly negative differences -> exact p = 2 / 2^10 = 1/512
    diffs = np.array([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -0.9, -1.0], dtype=np.float64)
    p_exact = paired_wilcoxon_exact(diffs)
    expected_p = 2.0 / (2**10)  # 0.001953125
    assert p_exact == pytest.approx(expected_p, abs=1e-12)
    assert p_exact == pytest.approx(float(wilcoxon(diffs, method="exact").pvalue), abs=1e-12)

    # 3. Holm-Bonferroni: [0.005, 0.01, 0.03, 0.04] -> [0.02, 0.03, 0.06, 0.06]
    p_raw = np.array([0.04, 0.005, 0.03, 0.01], dtype=np.float64)
    expected_holm = np.array([0.06, 0.02, 0.06, 0.03], dtype=np.float64)
    np.testing.assert_allclose(holm_bonferroni(p_raw), expected_holm, atol=1e-12, rtol=0.0)

    # 4. Seeded bootstrap CI is deterministic and brackets the sample mean
    ci1 = bootstrap_ci(diffs, n_resamples=2000, seed=123)
    ci2 = bootstrap_ci(diffs, n_resamples=2000, seed=123)
    assert ci1 == ci2
    assert ci1[0] < float(np.mean(diffs)) < ci1[1]
