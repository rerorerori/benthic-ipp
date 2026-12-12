"""Unit tests T5b.2–T5b.8 for M5b calibration-aware IPP (CPU, synthetic, analytical).

# docs/specs/05b-calibration.md §9
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benthic.common.seed import make_rng
from benthic.experiments.m5b.conditions import (
    CONDITIONS,
    M5B_ADAPTIVE_STRATEGIES,
    NZ_STRATEGIES,
    get_condition,
    make_m5b_model,
)
from benthic.experiments.m5b.runner import build_m5b_jobs
from benthic.ipp.loop import assign_cv_folds, run_mission
from benthic.ipp.reference_model import BootstrapLogistic
from benthic.ipp.strategies import (
    LawnmowerStrategy,
    RandomStrategy,
    build_belief_from_model,
    build_belief_from_samples,
    make_strategy,
    sample_grid_from_model,
)
from benthic.ipp.world import World, make_synthetic_world
from benthic.models.base import ProbClassifier
from benthic.models.calibration import (
    DEFAULT_T_GRID,
    apply_temperature_to_samples,
    search_temperature_grid,
)
from benthic.models.edl import EDLClassifier
from benthic.models.metrics import accuracy, predictive_entropy


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _make_small_world(seed: int = 7) -> World:
    return make_synthetic_world(
        H=32,
        W=32,
        K=3,
        D=4,
        corr_len_m=25.0,
        class_props=(0.5, 0.3, 0.2),
        feature_noise=0.5,
        cell_m=5.0,
        seed=seed,
    )


def test_t5b_2_temperature_on_samples_identity_extremes_and_entropy() -> None:
    """T5b.2: T=1 bit-exact identity; T->0 -> argmax; T=2 raises H, T=0.5 lowers H."""
    rng = make_rng(123)
    logits = rng.normal(0.0, 1.5, size=(8, 50, 3))
    samples = _softmax(logits)

    # 1) T == 1.0 must be bit-for-bit identical (no transform applied)
    out_t1 = apply_temperature_to_samples(samples, 1.0)
    assert np.array_equal(out_t1, samples)

    # 2) T -> 0 converges to argmax one-hot (test on shared-argmax samples)
    base_logits = np.array(
        [
            [2.0, 0.5, -1.0],
            [-0.5, 1.8, 0.2],
            [0.1, 0.2, 3.0],
        ],
        dtype=np.float64,
    )
    shared_samples = np.broadcast_to(_softmax(base_logits)[None, :, :], (4, 3, 3)).copy()
    sharp = apply_temperature_to_samples(shared_samples, 1e-3)
    mean_sharp = np.mean(sharp, axis=0)
    expected_onehot = np.eye(3, dtype=np.float64)
    np.testing.assert_allclose(mean_sharp, expected_onehot, atol=1e-12)

    # 3) T=2 increases entropy; T=0.5 decreases entropy (exact per-sample & coherent posterior mean)
    s_t2 = apply_temperature_to_samples(samples, 2.0)
    s_t05 = apply_temperature_to_samples(samples, 0.5)
    for s_idx in range(samples.shape[0]):
        assert np.all(predictive_entropy(s_t2[s_idx]) > predictive_entropy(samples[s_idx]))
        assert np.all(predictive_entropy(s_t05[s_idx]) < predictive_entropy(samples[s_idx]))

    # Coherent posterior samples around a shared latent mean: predictive mean entropy also monotone
    mean_logits = rng.normal(0.0, 1.5, size=(1, 50, 3))
    coh_samples = _softmax(mean_logits + rng.normal(0.0, 0.2, size=(8, 50, 3)))
    h_t1 = predictive_entropy(np.mean(coh_samples, axis=0))
    h_t2 = predictive_entropy(np.mean(apply_temperature_to_samples(coh_samples, 2.0), axis=0))
    h_t05 = predictive_entropy(np.mean(apply_temperature_to_samples(coh_samples, 0.5), axis=0))
    assert np.all(h_t2 > h_t1)
    assert np.all(h_t05 < h_t1)

    with pytest.raises(ValueError):
        apply_temperature_to_samples(samples, 0.0)
    with pytest.raises(ValueError):
        apply_temperature_to_samples(samples, -1.0)


def test_t5b_3_non_adaptive_nll_recon_invariant_to_temperature() -> None:
    """T5b.3: Lawnmower & random trajectories and nll_recon are identical across T in {0.5,1,2}."""
    world = _make_small_world(seed=11)
    for strat_kind in ("lawnmower", "random"):
        results = {}
        for temp in (0.5, 1.0, 2.0):
            if strat_kind == "lawnmower":
                strat = LawnmowerStrategy(lane_spacing_m=40.0, step_m=15.0, obs_radius_m=5.0)
            else:
                strat = RandomStrategy(step_m=15.0, n_candidates=8, seed=3)
            model = BootstrapLogistic(n_classes=3, n_members=5, seed=3)
            res = run_mission(
                world=world,
                strategy=strat,
                model=model,
                budget_m=240.0,
                init_transect_m=40.0,
                obs_radius_m=5.0,
                refit_every_m=80.0,
                n_samples=5,
                batch_size=256,
                seed=3,
                plan_temperature=temp,
                exact_refit=True,
            )
            results[temp] = res

        ref = results[1.0]
        for temp in (0.5, 2.0):
            cur = results[temp]
            np.testing.assert_array_equal(cur.waypoints, ref.waypoints)
            np.testing.assert_array_equal(cur.observed_mask, ref.observed_mask)
            np.testing.assert_array_equal(cur.observed_labels, ref.observed_labels)
            np.testing.assert_array_equal(
                cur.curve["nll_recon"].to_numpy(),
                ref.curve["nll_recon"].to_numpy(),
            )
            np.testing.assert_array_equal(
                cur.curve["nll"].to_numpy(),
                ref.curve["nll"].to_numpy(),
            )
            # Planning belief NLL changes when T != 1
            assert not np.allclose(
                cur.curve["nll_plan"].to_numpy(),
                ref.curve["nll_plan"].to_numpy(),
            )


def test_t5b_4_entropy_ranking_reversal_3class_vs_invariant_2class() -> None:
    """T5b.4: Spec §1 3-class counterexample reverses ranking; 2-class never reverses (1k pairs)."""
    # 3-class analytical counterexample: a=(2, 2, -3), b=(1.2, 0, 0)
    logits_3 = np.array([[2.0, 2.0, -3.0], [1.2, 0.0, 0.0]], dtype=np.float64)
    p_t1 = _softmax(logits_3)[None, :, :]  # (1, 2, 3)
    p_t05 = apply_temperature_to_samples(p_t1, 0.5)

    h_t1 = predictive_entropy(p_t1[0])
    h_t05 = predictive_entropy(p_t05[0])
    # At T=1: H(b) > H(a); at T=0.5: H(a) > H(b)
    assert h_t1[1] > h_t1[0]
    assert h_t05[0] > h_t05[1]

    # 2-class monotonicity: ranking must NEVER reverse across 1,000 random pairs
    rng = make_rng(2026)
    logits_2a = rng.normal(0.0, 2.0, size=(1000, 2))
    logits_2b = rng.normal(0.0, 2.0, size=(1000, 2))
    pa_1 = _softmax(logits_2a)[None, :, :]
    pb_1 = _softmax(logits_2b)[None, :, :]
    ha_1 = predictive_entropy(pa_1[0])
    hb_1 = predictive_entropy(pb_1[0])

    # Keep pairs with strictly distinct entropies (avoid floating tie noise)
    distinct = np.abs(ha_1 - hb_1) > 1e-9
    order_t1 = ha_1[distinct] > hb_1[distinct]

    for temp in (0.5, 2.0):
        ha_t = predictive_entropy(apply_temperature_to_samples(pa_1, temp)[0])
        hb_t = predictive_entropy(apply_temperature_to_samples(pb_1, temp)[0])
        order_t = ha_t[distinct] > hb_t[distinct]
        assert np.array_equal(order_t, order_t1)


def test_t5b_5_cv_fold_assignment_round_robin_and_partition() -> None:
    """T5b.5: 250 m segment round-robin K=3 fold assignment is deterministic and disjoint."""
    dists = np.array(
        [0.0, 120.0, 249.9, 250.0, 499.5, 500.0, 749.9, 750.0, 1000.0, 1250.0],
        dtype=np.float64,
    )
    expected = np.array([0, 0, 0, 1, 1, 2, 2, 0, 1, 2], dtype=np.int64)

    f1 = assign_cv_folds(dists, seg_m=250.0, n_folds=3)
    f2 = assign_cv_folds(dists, seg_m=250.0, n_folds=3)
    np.testing.assert_array_equal(f1, expected)
    np.testing.assert_array_equal(f1, f2)

    # Disjoint partition covering every observed cell exactly once
    sets = [set(np.flatnonzero(f1 == k).tolist()) for k in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            assert sets[i].isdisjoint(sets[j])
    assert set().union(*sets) == set(range(dists.size))


def test_t5b_6_t_grid_search_recovers_known_temperature() -> None:
    """T5b.6: Grid search recovers known T*=2.0 (and T*=0.5) on synthetic calibrated data."""
    rng = make_rng(99)
    n_pts = 8000
    k_cls = 3
    logits = rng.normal(0.0, 2.0, size=(n_pts, k_cls))
    uncal_samples = _softmax(logits)[None, :, :]  # T=1 samples

    for t_star in (2.0, 0.5):
        true_probs = _softmax(logits / t_star)
        cdf = np.cumsum(true_probs, axis=1)
        u = rng.random(n_pts)[:, None]
        y_true = np.argmax(u < cdf, axis=1).astype(np.int64)

        t_hat = search_temperature_grid(uncal_samples, y_true, t_grid=DEFAULT_T_GRID)
        nearest_grid_t = float(DEFAULT_T_GRID[int(np.argmin(np.abs(DEFAULT_T_GRID - t_star)))])
        assert t_hat == pytest.approx(nearest_grid_t, rel=0.0, abs=1e-12)


def test_t5b_7_edl_classifier_probabilities_samples_accuracy_and_vacuity() -> None:
    """T5b.7: EDL satisfies ProbClassifier, sums to 1, seeded Dirichlet, acc>0.9, OOD vacuity."""
    rng = make_rng(42)
    n_per = 150
    c0 = rng.normal(loc=[-3.0, -3.0], scale=0.5, size=(n_per, 2))
    c1 = rng.normal(loc=[3.0, 3.0], scale=0.5, size=(n_per, 2))
    x_tr = np.vstack([c0, c1])
    y_tr = np.concatenate([np.zeros(n_per, dtype=np.int64), np.ones(n_per, dtype=np.int64)])

    c0_te = rng.normal(loc=[-3.0, -3.0], scale=0.5, size=(50, 2))
    c1_te = rng.normal(loc=[3.0, 3.0], scale=0.5, size=(50, 2))
    x_te = np.vstack([c0_te, c1_te])
    y_te = np.concatenate([np.zeros(50, dtype=np.int64), np.ones(50, dtype=np.int64)])

    clf1 = EDLClassifier(
        n_classes=2,
        hidden_dims=(32, 32),
        epochs=80,
        lr=1e-2,
        weight_decay=5.0,
        seed=7,
    )
    assert isinstance(clf1, ProbClassifier)
    clf1.fit(x_tr, y_tr)

    probs = clf1.predict_proba(x_te)
    assert probs.shape == (100, 2)
    np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-12)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert accuracy(probs, y_te) > 0.90

    # Seeded Dirichlet samples reproducibility
    s1 = clf1.predict_proba_samples(x_te, n_samples=16)
    assert s1.shape == (16, 100, 2)
    np.testing.assert_allclose(np.sum(s1, axis=2), 1.0, atol=1e-12)

    clf2 = EDLClassifier(
        n_classes=2,
        hidden_dims=(32, 32),
        epochs=80,
        lr=1e-2,
        weight_decay=5.0,
        seed=7,
    ).fit(x_tr, y_tr)
    s2 = clf2.predict_proba_samples(x_te, n_samples=16)
    np.testing.assert_array_equal(s1, s2)

    # Vacuity K / sum(alpha) higher at points distant from training clusters (boundary/off-axis)
    vac_id = float(np.mean(clf1.predict_vacuity(x_tr)))
    x_ood = np.array([[0.0, 0.0], [-4.0, 4.0], [4.0, -4.0]], dtype=np.float64)
    vac_ood = float(np.mean(clf1.predict_vacuity(x_ood)))
    assert vac_ood > vac_id


def test_t5b_8_curve_columns_nll_cal_nan_and_t_oracle_valid() -> None:
    """T5b.8: nll_cal/t_cv are NaN outside CV; t_oracle is finite and in t_grid on every row."""
    world = _make_small_world(seed=19)

    for plan_temp in (1.0, 0.5, 2.0, "oracle", "cv"):
        strat = make_strategy(
            "bald_greedy",
            step_m=15.0,
            n_candidates=8,
            obs_radius_m=5.0,
            lane_spacing_m=40.0,
            replan_m=60.0,
            goal_block_m=40.0,
            goal_len_m=80.0,
            seed=5,
        )
        model = BootstrapLogistic(n_classes=3, n_members=5, seed=5)
        res = run_mission(
            world=world,
            strategy=strat,
            model=model,
            budget_m=240.0,
            init_transect_m=40.0,
            obs_radius_m=5.0,
            refit_every_m=80.0,
            n_samples=5,
            batch_size=256,
            seed=5,
            plan_temperature=plan_temp,
            recal_every_m=160.0,
            recal_seg_m=40.0,
            recal_n_folds=3,
            recal_min_fold_obs=5,
            model_factory=lambda: BootstrapLogistic(n_classes=3, n_members=5, seed=5),
            exact_refit=True,
        )
        df = res.curve
        for col in (
            "nll_recon",
            "ece_recon",
            "acc_recon",
            "nll_plan",
            "ece_plan",
            "nll_cal",
            "ece_cal",
            "nll_recon_unobs",
            "t_plan",
            "t_oracle",
            "t_cv",
            "recal_skipped",
            "rho_ent_err",
        ):
            assert col in df.columns

        t_or = df["t_oracle"].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(t_or))
        for val in t_or:
            assert np.any(np.isclose(DEFAULT_T_GRID, val, rtol=0.0, atol=1e-12))

        if plan_temp == "cv":
            assert np.all(np.isfinite(df["nll_cal"].to_numpy(dtype=np.float64)))
            assert np.all(np.isfinite(df["ece_cal"].to_numpy(dtype=np.float64)))
            assert np.all(np.isfinite(df["t_cv"].to_numpy(dtype=np.float64)))
            np.testing.assert_array_equal(
                df["t_plan"].to_numpy(dtype=np.float64),
                df["t_cv"].to_numpy(dtype=np.float64),
            )
        else:
            assert np.all(np.isnan(df["nll_cal"].to_numpy(dtype=np.float64)))
            assert np.all(np.isnan(df["ece_cal"].to_numpy(dtype=np.float64)))
            assert np.all(np.isnan(df["t_cv"].to_numpy(dtype=np.float64)))
            if plan_temp == "oracle":
                np.testing.assert_array_equal(
                    df["t_plan"].to_numpy(dtype=np.float64),
                    t_or,
                )
            else:
                np.testing.assert_allclose(
                    df["t_plan"].to_numpy(dtype=np.float64),
                    float(plan_temp),
                )


def test_build_belief_refactor_bit_identical() -> None:
    """sample_grid_from_model + build_belief_from_samples matches build_belief_from_model."""
    world = _make_small_world(seed=31)
    rows, cols = np.nonzero(world.valid)
    x_obs = world.features[rows[:60], cols[:60]]
    y_obs = world.labels[rows[:60], cols[:60]]
    model = BootstrapLogistic(n_classes=3, n_members=5, seed=31).fit(x_obs, y_obs)

    b_direct = build_belief_from_model(model, world, n_samples=5, batch_size=128)
    samples, vr, vc = sample_grid_from_model(model, world, n_samples=5, batch_size=128)
    b_split = build_belief_from_samples(samples, vr, vc, world, temperature=1.0)

    assert np.array_equal(b_direct.probs, b_split.probs)
    assert np.array_equal(b_direct.entropy, b_split.entropy)
    assert np.array_equal(b_direct.mutual_info, b_split.mutual_info)


def test_m5b_conditions_and_job_builder(tmp_path: Path) -> None:
    """Condition registry and job builder produce Spec §4/§11 layout without running."""
    assert set(M5B_ADAPTIVE_STRATEGIES) == {"entropy_greedy", "bald_greedy", "thesis_hybrid"}
    assert set(NZ_STRATEGIES) == {"bald_greedy", "thesis_hybrid", "lawnmower"}
    assert "T05" in CONDITIONS and "CV" in CONDITIONS and "EDL" in CONDITIONS
    assert get_condition("T05").plan_temperature == 0.5
    assert get_condition("NZ20").obs_flip_prob == 0.2

    models_cfg = {
        "n_classes": 3,
        "edl": {
            "hidden_dims": [32, 32],
            "epochs": 10,
            "lr": 1e-2,
            "weight_decay": 5.0,
            "train_batch_size": 64,
            "batch_size": 256,
            "device": "cpu",
        },
    }
    edl = make_m5b_model("edl", models_cfg, seed=0)
    assert isinstance(edl, EDLClassifier)

    windows_df = pd.DataFrame(
        [
            {
                "block": "offshore_half_moon_bay",
                "role": "eval",
                "window_id": "hmb_e00",
                "row0": 0,
                "col0": 0,
                "h": 200,
                "w": 200,
            }
        ]
    )
    cfg = {
        "output_dir": str(tmp_path / "m5b"),
        "budgets_m": [4000, 5500, 8000],
        "seeds": [0, 1],
    }
    jobs = build_m5b_jobs(cfg, windows_df, condition_codes=["T05", "NZ10"])
    # T05: 3 lawnmower budgets + 3 adaptive = 6 per seed -> 12
    # NZ10: 3 lawnmower budgets + 2 adaptive = 5 per seed -> 10
    assert len(jobs) == 22
    expected_tail = str(
        Path("runs")
        / "T05"
        / "gp"
        / "offshore_half_moon_bay"
        / "hmb_e00"
        / "bald_greedy"
        / "b8000"
        / "s0"
    )
    assert any(expected_tail in str(j.run_dir) for j in jobs)
