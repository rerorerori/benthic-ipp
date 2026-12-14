"""Unit tests T5c.1, T5c.2, T5c.3, T5c.5, T5c.6 for M5c IBV planner (CPU, synthetic).

# docs/specs/05c-ibv.md §8
"""

from __future__ import annotations

from pathlib import Path

import gpytorch
import numpy as np
import pandas as pd
import pytest
import torch

from benthic.common.seed import make_rng
from benthic.experiments.m5c.runner import build_m5c_jobs
from benthic.ipp.ibv import (
    IBVBeliefHook,
    compute_ibv_map,
    compute_ibv_utility_from_moments,
    extract_svgp_var_and_cov,
    sample_reference_indices,
)
from benthic.ipp.loop import run_mission
from benthic.ipp.strategies import Belief, IBVGreedyStrategy, build_belief_from_model, make_strategy
from benthic.ipp.vehicle import make_initial_state
from benthic.ipp.world import make_synthetic_world
from benthic.models.ensemble import DeepEnsemble
from benthic.models.gp import SparseGPClassifier


def test_t5c_1_ibv_formula_hand_calculated() -> None:
    """T5c.1: IBV utility matches hand-computed analytical values for K=1 and K=2."""
    # --- K = 1 ---
    # p = [[0.5], [0.2]] -> (p(1-p))^2 = [0.0625, 0.0256]
    # Var = [[1.0, 2.0]], tau_sq = 1.0 -> denom = [2.0, 3.0]
    # Cov = [[[0.8, 0.5], [0.0, 1.5]]] -> Cov^2 = [[[0.64, 0.25], [0.0, 2.25]]]
    # u(0) = (0.0625*0.64 + 0.0256*0.25) / 2.0 = 0.0464 / 2.0 = 0.0232
    # u(1) = (0.0625*0.0  + 0.0256*2.25) / 3.0 = 0.0576 / 3.0 = 0.0192
    ref_probs_1 = np.array([[0.5], [0.2]], dtype=np.float64)
    cand_var_1 = np.array([[1.0, 2.0]], dtype=np.float64)
    cand_cov_1 = np.array([[[0.8, 0.5], [0.0, 1.5]]], dtype=np.float64)
    u_1 = compute_ibv_utility_from_moments(ref_probs_1, cand_var_1, cand_cov_1, tau_sq=1.0)
    np.testing.assert_allclose(u_1, np.array([0.0232, 0.0192]), rtol=0.0, atol=1e-12)

    # --- K = 2 ---
    # p = [[0.5, 0.5], [0.2, 0.8]] -> weights = [[0.0625, 0.0256], [0.0625, 0.0256]]
    # Var = [[1.0, 3.0], [0.5, 1.5]], tau_sq = 0.5 -> denom = [[1.5, 3.5], [1.0, 2.0]]
    # Cov_k0 = [[0.6, 0.2], [0.4, 0.8]], Cov_k1 = [[0.5, 0.1], [0.3, 0.5]]
    ref_probs_2 = np.array([[0.5, 0.5], [0.2, 0.8]], dtype=np.float64)
    cand_var_2 = np.array([[1.0, 3.0], [0.5, 1.5]], dtype=np.float64)
    cand_cov_2 = np.array(
        [
            [[0.6, 0.2], [0.4, 0.8]],
            [[0.5, 0.1], [0.3, 0.5]],
        ],
        dtype=np.float64,
    )
    expected_u0 = (0.0625 * 0.36 + 0.0256 * 0.04) / 1.5 + (0.0625 * 0.25 + 0.0256 * 0.01) / 1.0
    expected_u1 = (0.0625 * 0.16 + 0.0256 * 0.64) / 3.5 + (0.0625 * 0.09 + 0.0256 * 0.25) / 2.0
    u_2 = compute_ibv_utility_from_moments(ref_probs_2, cand_var_2, cand_cov_2, tau_sq=0.5)
    np.testing.assert_allclose(u_2, np.array([expected_u0, expected_u1]), rtol=0.0, atol=1e-12)


def test_t5c_2_svgp_variational_cov_and_chunk_invariance() -> None:
    """T5c.2: Extracted Var/Cov match full GPyTorch dense posterior within 1e-6; chunk invariant."""
    rng = make_rng(7)
    x_tr = rng.normal(0.0, 1.0, size=(80, 4))
    y_tr = np.argmax(x_tr[:, :3], axis=1).astype(np.int64)

    gp = SparseGPClassifier(
        n_classes=3,
        n_inducing=16,
        epochs=25,
        lr=5e-2,
        train_batch_size=64,
        n_mc_samples=16,
        num_likelihood_samples=8,
        kmeans_n_init=1,
        device="cpu",
        seed=7,
    ).fit(x_tr, y_tr)

    # Candidate points (include 5 shared points with reference set to test overlap safety)
    x_ref = rng.normal(0.0, 1.0, size=(15, 4))
    x_cand = np.vstack([x_ref[:5], rng.normal(0.0, 1.0, size=(40, 4))])

    # Ground-truth full joint variational posterior covariance from GPyTorch (no fast_pred_var)
    assert gp._model is not None
    base_vs = gp._model.variational_strategy.base_variational_strategy
    x_joint = torch.as_tensor(
        gp._standardize(np.vstack([x_cand, x_ref])),
        dtype=torch.float32,
        device=gp.device,
    )
    with torch.no_grad(), gpytorch.settings.cholesky_jitter(1e-4):
        cov_full = base_vs(x_joint).covariance_matrix.to(dtype=torch.float64).cpu().numpy()

    n_c = x_cand.shape[0]
    var_ref_full = np.diagonal(cov_full[:, :n_c, :n_c], axis1=-2, axis2=-1)
    cov_ref_full = cov_full[:, :n_c, n_c:]

    var_chunked, cov_chunked = extract_svgp_var_and_cov(gp, x_cand, x_ref, chunk_size=16)
    var_single, cov_single = extract_svgp_var_and_cov(gp, x_cand, x_ref, chunk_size=1024)

    np.testing.assert_allclose(var_chunked, var_ref_full, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(cov_chunked, cov_ref_full, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(var_chunked, var_single, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(cov_chunked, cov_single, rtol=0.0, atol=1e-6)

    # Full map utility invariance across chunk sizes
    world = make_synthetic_world(
        H=16,
        W=16,
        K=3,
        D=4,
        corr_len_m=20.0,
        class_props=(0.4, 0.35, 0.25),
        feature_noise=0.4,
        cell_m=5.0,
        seed=13,
    )
    belief = build_belief_from_model(gp, world, n_samples=8, batch_size=256)
    u_c16 = compute_ibv_map(
        gp, world, belief, n_ref=32, tau_sq=1.0, seed=13, refit_index=0, chunk_size=16
    )
    u_c1024 = compute_ibv_map(
        gp, world, belief, n_ref=32, tau_sq=1.0, seed=13, refit_index=0, chunk_size=1024
    )
    np.testing.assert_allclose(u_c16, u_c1024, rtol=0.0, atol=1e-6)


def test_t5c_3_nonnegative_and_far_point_lower_utility() -> None:
    """T5c.3: u(c) >= 0 everywhere; feature-space far point has strictly lower utility than ID."""
    rng = make_rng(21)
    x_tr = rng.normal(0.0, 1.0, size=(90, 4))
    y_tr = np.argmax(x_tr[:, :3], axis=1).astype(np.int64)

    gp = SparseGPClassifier(
        n_classes=3,
        n_inducing=16,
        epochs=25,
        lr=5e-2,
        train_batch_size=64,
        n_mc_samples=16,
        num_likelihood_samples=8,
        kmeans_n_init=1,
        device="cpu",
        seed=21,
    ).fit(x_tr, y_tr)

    x_ref = rng.normal(0.0, 0.8, size=(32, 4))
    ref_probs = gp.predict_proba(x_ref)
    x_id = np.zeros((1, 4), dtype=np.float64)
    x_far = np.full((1, 4), 25.0, dtype=np.float64)
    x_cands = np.vstack([x_id, x_far, rng.normal(0.0, 2.0, size=(20, 4))])

    cand_var, cand_cov = extract_svgp_var_and_cov(gp, x_cands, x_ref, chunk_size=16)
    u = compute_ibv_utility_from_moments(ref_probs, cand_var, cand_cov, tau_sq=1.0)
    assert np.all(u >= 0.0)
    assert u[1] < u[0]


def test_t5c_5_ibv_greedy_reproducible_and_seed_changes_ref_set() -> None:
    """T5c.5: Same seed -> bit-identical ibv_greedy mission; different seed/refit -> different R."""
    r_s0_0 = sample_reference_indices(n_valid=500, n_ref=64, seed=0, refit_index=0)
    r_s0_0_again = sample_reference_indices(n_valid=500, n_ref=64, seed=0, refit_index=0)
    r_s1_0 = sample_reference_indices(n_valid=500, n_ref=64, seed=1, refit_index=0)
    r_s0_1 = sample_reference_indices(n_valid=500, n_ref=64, seed=0, refit_index=1)

    np.testing.assert_array_equal(r_s0_0, r_s0_0_again)
    assert not np.array_equal(r_s0_0, r_s1_0)
    assert not np.array_equal(r_s0_0, r_s0_1)

    world = make_synthetic_world(
        H=20,
        W=20,
        K=3,
        D=4,
        corr_len_m=20.0,
        class_props=(0.5, 0.3, 0.2),
        feature_noise=0.5,
        cell_m=5.0,
        seed=5,
    )

    def _run_once() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gp = SparseGPClassifier(
            n_classes=3,
            n_inducing=12,
            epochs=15,
            lr=5e-2,
            train_batch_size=64,
            n_mc_samples=8,
            num_likelihood_samples=4,
            kmeans_n_init=1,
            device="cpu",
            seed=3,
        )
        strat = make_strategy(
            "ibv_greedy",
            step_m=15.0,
            n_candidates=8,
            obs_radius_m=5.0,
            lane_spacing_m=40.0,
            replan_m=60.0,
            goal_block_m=40.0,
            goal_len_m=80.0,
            seed=3,
        )
        hook = IBVBeliefHook(n_ref=32, tau_sq=1.0, seed=3, chunk_size=64)
        res = run_mission(
            world=world,
            strategy=strat,
            model=gp,
            budget_m=120.0,
            init_transect_m=30.0,
            obs_radius_m=5.0,
            refit_every_m=45.0,
            n_samples=6,
            batch_size=128,
            seed=3,
            exact_refit=True,
            belief_hook=hook,
        )
        assert len(hook.refit_times_s) == res.n_refits
        return res.waypoints, res.observed_mask, res.curve["nll"].to_numpy()

    wp1, mask1, nll1 = _run_once()
    wp2, mask2, nll2 = _run_once()
    np.testing.assert_array_equal(wp1, wp2)
    np.testing.assert_array_equal(mask1, mask2)
    np.testing.assert_array_equal(nll1, nll2)


def test_t5c_6_error_guards_non_gp_and_missing_extras() -> None:
    """T5c.6: DeepEnsemble with IBV raises TypeError; missing extras['ibv'] raises ValueError."""
    world = make_synthetic_world(
        H=12,
        W=12,
        K=3,
        D=4,
        corr_len_m=15.0,
        class_props=(0.5, 0.3, 0.2),
        feature_noise=0.5,
        cell_m=5.0,
        seed=9,
    )
    rows, cols = np.nonzero(world.valid)
    ens = DeepEnsemble(
        n_classes=3,
        n_members=2,
        hidden_dims=(16,),
        epochs=5,
        seed=9,
    ).fit(world.features[rows[:30], cols[:30]], world.labels[rows[:30], cols[:30]])
    belief = build_belief_from_model(ens, world, n_samples=2, batch_size=64)

    with pytest.raises(TypeError, match="SparseGPClassifier"):
        compute_ibv_map(ens, world, belief, n_ref=16, tau_sq=1.0, seed=9, refit_index=0)

    hook = IBVBeliefHook(n_ref=16, tau_sq=1.0, seed=9)
    with pytest.raises(TypeError, match="SparseGPClassifier"):
        hook(ens, world, belief, 0)

    strat = IBVGreedyStrategy(step_m=10.0, n_candidates=8, obs_radius_m=5.0, seed=9)
    state = make_initial_state((20.0, 20.0), budget_m=100.0, world=world)
    with pytest.raises(ValueError, match="ibv"):
        strat.next_waypoint(state, world, belief)

    belief_wrong_extra = Belief(
        probs=belief.probs,
        entropy=belief.entropy,
        mutual_info=belief.mutual_info,
        extras={"other": np.zeros((12, 12))},
    )
    with pytest.raises(ValueError, match="ibv"):
        strat.next_waypoint(state, world, belief_wrong_extra)


def test_m5c_job_builder_layout(tmp_path: Path) -> None:
    """M5c job builder produces Spec §9 layout for 20 eval windows x 3 seeds."""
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
            },
            {
                "block": "offshore_half_moon_bay",
                "role": "pilot",
                "window_id": "hmb_p00",
                "row0": 200,
                "col0": 0,
                "h": 200,
                "w": 200,
            },
        ]
    )
    cfg = {
        "output_dir": str(tmp_path / "m5c"),
        "budgets_m": [4000, 5500, 8000],
        "seeds": [0, 1, 2],
        "ibv": {"n_ref": 1024, "chunk_size": 1024, "tau_sq": 1.0},
    }
    jobs = build_m5c_jobs(cfg, windows_df, window_role="eval")
    assert len(jobs) == 3
    tail = str(
        Path("runs") / "gp" / "offshore_half_moon_bay" / "hmb_e00" / "ibv_greedy" / "b8000" / "s0"
    )
    assert tail in str(jobs[0].run_dir)


# ---------------------------------------------------------------------------
# SAPMA-1 tests (docs/specs/05c-ibv.md, Sec. 11.6): ibv_v2 and bv_greedy
# ---------------------------------------------------------------------------

_ANYOSA_ALPHA = 0.58


def _binary_delta_exact(mu: float, s2: float, x2: float) -> tuple[float, float]:
    """Anyosa et al. closed-form expected BV reduction and current probability."""
    from scipy.stats import multivariate_normal, norm

    a = _ANYOSA_ALPHA
    m = a * mu / np.sqrt(1.0 + a * a * s2)
    rho = -a * a * x2 / (1.0 + a * a * s2)
    phi2 = multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]).cdf([m, -m])
    p = float(norm.cdf(m))
    return p * (1.0 - p) - float(phi2), p


def _binary_delta_gh(mu: float, s2: float, x2: float) -> float:
    from scipy.stats import norm

    a = _ANYOSA_ALPHA
    z, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / np.sum(w)
    r = a / np.sqrt(1.0 + a * a * (s2 - x2))
    mu_hat = mu + np.sqrt(x2) * z
    p = norm.cdf(a * mu / np.sqrt(1.0 + a * a * s2))
    return float(p * (1.0 - p) - np.sum(w * norm.cdf(r * mu_hat) * norm.cdf(-r * mu_hat)))


def _u1_binary_term(p: float, s2: float, x2: float) -> float:
    """u1 per-reference term for K=2 with only latent 0 informative, Var_c=1, p_cand=p."""
    from benthic.ipp.ibv import compute_ibv_v2_utility_from_moments

    tau = min(1.0 / (p * (1.0 - p)), 1e4)
    cov = np.sqrt(x2 * (1.0 + tau))
    return float(
        compute_ibv_v2_utility_from_moments(
            p_ref=np.array([[p, 1.0 - p]]),
            var_ref=np.array([[s2], [s2]]),
            var_cand=np.array([[1.0], [1.0]]),
            cov=np.array([[[cov]], [[0.0]]]),
            p_cand=np.array([[p, 1.0 - p]]),
        )[0]
    )


def test_t5c_7_binary_oracle() -> None:
    """T5c.7: closed form = Gauss-Hermite, bounds, u1 ratio band, 1-D GP Spearman."""
    from scipy.stats import norm, spearmanr

    a = _ANYOSA_ALPHA
    for p_t in (0.1, 0.3, 0.5, 0.7, 0.9):
        for s2 in (0.5, 1.0, 2.0, 4.0):
            for frac in (0.05, 0.1):
                x2 = frac * s2
                mu = float(norm.ppf(p_t)) * np.sqrt(1.0 + a * a * s2) / a
                d_ex, p = _binary_delta_exact(mu, s2, x2)
                # (a)
                assert abs(_binary_delta_gh(mu, s2, x2) - d_ex) < 1e-4
                # (b)
                assert 0.0 <= d_ex <= p * (1.0 - p) + 1e-12
                ratio_u1 = _u1_binary_term(p, s2, x2) / (2.0 * d_ex)
                ratio_u0 = (p * (1.0 - p)) ** 2 * x2 / d_ex
                # (c) SAPMA-2 (spec 11.8): ratio -> R_p(p) * R_sigma(s2), lambda^2 = pi/8 in u1 but
                # alpha = 0.58 in oracle; analytic min ~0.71 (p=0.1, s2=4), ~0.68 at finite xi^2.
                assert 0.65 <= ratio_u1 <= 1.25, (p_t, s2, frac, ratio_u1)
                if s2 >= 4.0 or (s2 >= 2.0 and 0.3 <= p_t <= 0.7):
                    assert abs(np.log(ratio_u1)) < abs(np.log(ratio_u0)), (
                        p_t,
                        s2,
                        ratio_u1,
                        ratio_u0,
                    )

    # (d) synthetic 1-D binary GP: ~200 candidates, 60 reference cells
    rng = make_rng(7)
    xs = np.linspace(0.0, 10.0, 260)
    k_full = 1.5 * np.exp(-0.5 * (xs[:, None] - xs[None, :]) ** 2 / 0.8**2)
    obs = rng.choice(xs.size, size=8, replace=False)
    k_oo = k_full[np.ix_(obs, obs)] + 0.3 * np.eye(obs.size)
    k_xo = k_full[:, obs]
    post_cov = k_full - k_xo @ np.linalg.solve(k_oo, k_xo.T)
    post_mu = k_xo @ np.linalg.solve(k_oo, rng.normal(0.0, 1.5, size=obs.size))
    ref = np.sort(rng.choice(xs.size, size=60, replace=False))
    cands = np.setdiff1d(np.arange(xs.size), ref)[:200]
    p_all = norm.cdf(a * post_mu / np.sqrt(1.0 + a * a * np.diag(post_cov)))
    u_v1 = np.empty(cands.size)
    u_ex = np.empty(cands.size)
    from benthic.ipp.ibv import compute_ibv_v2_utility_from_moments

    for i, c in enumerate(cands):
        pc = float(p_all[c])
        tau = min(1.0 / (pc * (1.0 - pc)), 1e4)
        cov_cj = post_cov[c, ref]
        x2 = cov_cj**2 / (post_cov[c, c] + tau)
        u_ex[i] = sum(
            _binary_delta_exact(float(post_mu[j]), float(post_cov[j, j]), float(x2[k]))[0]
            for k, j in enumerate(ref)
        )
        u_v1[i] = compute_ibv_v2_utility_from_moments(
            p_ref=np.stack([p_all[ref], 1.0 - p_all[ref]], axis=1),
            var_ref=np.stack([np.diag(post_cov)[ref]] * 2),
            var_cand=np.array([[post_cov[c, c]], [post_cov[c, c]]]),
            cov=np.stack([cov_cj[None, :], np.zeros((1, ref.size))]),
            p_cand=np.array([[pc, 1.0 - pc]]),
        )[0]
    rho = spearmanr(u_v1, u_ex).statistic
    assert rho >= 0.9, rho


def test_t5c_8_k3_weights_and_cap() -> None:
    """T5c.8: K=3 hand-calculated w_jl and the per-reference Bernoulli-variance cap."""
    from benthic.ipp.ibv import IBV_V2_LAMBDA_SQ, compute_ibv_v2_utility_from_moments

    lam = IBV_V2_LAMBDA_SQ
    # Reference 0: p = (1/3,1/3,1/3), Var_l(j) = 1 -> w = (1/9)(4/9 + 2/9)/(1+lam) = (2/27)/(1+lam)
    # Reference 1: p = (0.5,0.5,0), Var = 0 -> w = (0.25*(0.25+0.25), same, 0) = (0.125, 0.125, 0)
    p_ref = np.array([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0.0]])
    var_ref = np.array([[1.0, 0.0]] * 3)
    p_c = np.array([[0.5, 0.25, 0.25]])
    tau = np.array([4.0, 1.0 / (0.25 * 0.75), 1.0 / (0.25 * 0.75)])
    var_c = np.array([[0.5], [1.0], [2.0]])
    cov = np.array([[[0.3, 0.2]], [[0.1, 0.4]], [[0.2, 0.0]]])
    w0 = (2.0 / 27.0) / (1.0 + lam)
    w1 = np.array([0.125, 0.125, 0.0])
    term0 = sum(w0 * cov[k, 0, 0] ** 2 / (var_c[k, 0] + tau[k]) for k in range(3))
    term1 = sum(w1[k] * cov[k, 0, 1] ** 2 / (var_c[k, 0] + tau[k]) for k in range(3))
    u = compute_ibv_v2_utility_from_moments(p_ref, var_ref, var_c, cov, p_c)
    np.testing.assert_allclose(u, [term0 + term1], rtol=1e-12, atol=0.0)

    # Cap: a huge covariance saturates each reference term at sum_k p(1-p)
    cov_big = np.full((3, 1, 2), 1e3)
    u_cap = compute_ibv_v2_utility_from_moments(p_ref, var_ref, var_c, cov_big, p_c)
    np.testing.assert_allclose(u_cap, [2.0 / 3.0 + 0.5], rtol=1e-12, atol=0.0)

    # tau clipping at p in {0, 1}: finite utility
    p_c_edge = np.array([[1.0, 0.0, 0.0]])
    u_edge = compute_ibv_v2_utility_from_moments(p_ref, var_ref, var_c, cov, p_c_edge)
    assert np.all(np.isfinite(u_edge)) and np.all(u_edge >= 0.0)


def _small_gp_world_and_belief():  # type: ignore[no-untyped-def]
    world = make_synthetic_world(
        H=20,
        W=20,
        K=3,
        D=4,
        corr_len_m=20.0,
        class_props=(0.5, 0.3, 0.2),
        feature_noise=0.5,
        cell_m=5.0,
        seed=5,
    )
    gp = SparseGPClassifier(
        n_classes=3,
        n_inducing=12,
        epochs=15,
        lr=5e-2,
        train_batch_size=64,
        n_mc_samples=8,
        num_likelihood_samples=4,
        kmeans_n_init=1,
        device="cpu",
        seed=3,
    )
    rows, cols = np.nonzero(world.valid)
    sel = make_rng(1).choice(rows.size, size=60, replace=False)
    gp.fit(world.features[rows[sel], cols[sel]], world.labels[rows[sel], cols[sel]])
    belief = build_belief_from_model(gp, world, n_samples=6, batch_size=128)
    return world, gp, belief


def test_t5c_9_ibv_v1_bit_exact_with_reference() -> None:
    """T5c.9: version='v1' (default) reproduces the pre-SAPMA ibv_greedy outputs bit-for-bit.

    Reference arrays were produced with the pre-change commit 3183b67 (tests/data/t5c9_ref.npz).
    """
    ref = np.load(Path(__file__).parent / "data" / "t5c9_ref.npz")
    world, gp, belief = _small_gp_world_and_belief()
    m = compute_ibv_map(
        gp, world, belief, n_ref=32, tau_sq=1.0, seed=3, refit_index=2, chunk_size=64
    )
    np.testing.assert_array_equal(m, ref["ibv_map"])
    m_v2 = compute_ibv_map(
        gp, world, belief, n_ref=32, tau_sq=1.0, seed=3, refit_index=2, chunk_size=64, version="v2"
    )
    assert np.all(m_v2 >= 0.0) and not np.array_equal(m_v2, m)

    strat = make_strategy(
        "ibv_greedy",
        step_m=15.0,
        n_candidates=8,
        obs_radius_m=5.0,
        lane_spacing_m=40.0,
        replan_m=60.0,
        goal_block_m=40.0,
        goal_len_m=80.0,
        seed=3,
    )
    gp2 = SparseGPClassifier(
        n_classes=3,
        n_inducing=12,
        epochs=15,
        lr=5e-2,
        train_batch_size=64,
        n_mc_samples=8,
        num_likelihood_samples=4,
        kmeans_n_init=1,
        device="cpu",
        seed=3,
    )
    res = run_mission(
        world=world,
        strategy=strat,
        model=gp2,
        budget_m=120.0,
        init_transect_m=30.0,
        obs_radius_m=5.0,
        refit_every_m=45.0,
        n_samples=6,
        batch_size=128,
        seed=3,
        exact_refit=True,
        belief_hook=IBVBeliefHook(n_ref=32, tau_sq=1.0, seed=3, chunk_size=64),
    )
    np.testing.assert_array_equal(res.waypoints, ref["waypoints"])
    np.testing.assert_array_equal(res.curve["nll"].to_numpy(), ref["nll"])


def test_t5c_10_bv_greedy_field_and_candidates() -> None:
    """T5c.10: bv_greedy field = sum_k p(1-p); same candidate loop as entropy_greedy."""
    from benthic.ipp.strategies import BVGreedyStrategy, generate_candidates

    world, _gp, belief = _small_gp_world_and_belief()
    bv = make_strategy(
        "bv_greedy",
        step_m=15.0,
        n_candidates=8,
        obs_radius_m=5.0,
        lane_spacing_m=40.0,
        replan_m=60.0,
        goal_block_m=40.0,
        goal_len_m=80.0,
        seed=3,
    )
    assert isinstance(bv, BVGreedyStrategy)
    field = bv._select_field(belief)
    expected = np.sum(belief.probs * (1.0 - belief.probs), axis=-1)
    np.testing.assert_allclose(field, expected, rtol=0.0, atol=1e-15)
    assert not np.allclose(field[world.valid], belief.entropy[world.valid])
    # hand check on one cell
    r, c = np.argwhere(world.valid)[0]
    p = belief.probs[r, c]
    assert field[r, c] == pytest.approx(float(np.sum(p * (1 - p))), abs=1e-15)

    # Same candidate set as entropy_greedy; different choice when BV and entropy disagree (AG-13).
    from benthic.ipp.strategies import (
        EntropyGreedyStrategy,
        _UtilityGreedyBase,
        build_belief_from_probs,
    )

    assert isinstance(bv, _UtilityGreedyBase)
    assert BVGreedyStrategy.next_waypoint is EntropyGreedyStrategy.next_waypoint
    w24 = make_synthetic_world(
        H=24,
        W=24,
        K=3,
        D=4,
        corr_len_m=20.0,
        class_props=(0.5, 0.3, 0.2),
        feature_noise=0.5,
        cell_m=5.0,
        seed=5,
    )
    probs = np.full((24, 24, 3), 1.0 / 3.0, dtype=np.float64)
    probs[:12, :] = [0.5, 0.5, 0.0]  # BV 0.500, H 0.693
    probs[12:, :] = [0.70, 0.15, 0.15]  # BV 0.465, H 0.819
    b_diff = build_belief_from_probs(probs, w24.valid)
    kw = dict(
        step_m=15.0,
        n_candidates=8,
        obs_radius_m=5.0,
        lane_spacing_m=40.0,
        replan_m=60.0,
        goal_block_m=40.0,
        goal_len_m=80.0,
        seed=0,
    )
    ent = make_strategy("entropy_greedy", **kw)
    bv2 = make_strategy("bv_greedy", **kw)
    st = make_initial_state((60.0, 60.0), budget_m=200.0, world=w24)
    assert generate_candidates(st, w24, bv2.step_m, bv2.n_candidates) == generate_candidates(
        st, w24, ent.step_m, ent.n_candidates
    )
    assert bv2.next_waypoint(st, w24, b_diff) != ent.next_waypoint(st, w24, b_diff)
