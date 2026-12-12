"""Unit tests for synthetic Gaussian data and analytical Bayes posterior (M3)."""

from __future__ import annotations

import numpy as np
import pytest

from benthic.models.metrics import PROB_SUM_ATOL, ece
from benthic.models.synthetic import (
    bayes_posterior,
    make_class_means,
    make_gaussian_classes,
    make_ood,
)


def test_bayes_posterior_matches_monte_carlo_conditional_frequencies() -> None:
    """Analytical Bayes posterior matches Monte Carlo empirical class frequencies.

    Justification of tolerances:
        1. Bin-wise conditional frequency check (N = 200_000, 10 probability bins):
           Given independent Bernoulli indicators 1[y_i == k] with true probabilities
           p_i = p_bayes[i, k], the bin average has exact standard error
           SE_b = sqrt(sum_{i in b} p_i * (1 - p_i)) / n_b.
           A 4.5-sigma bound (P(|Z| > 4.5) ~ 6.8e-6 per test, < 2.1e-4 across
           3 * 10 = 30 tests) is tight enough to catch any formula bug while
           having negligible false-failure rate on a fixed seed.
        2. Local ball Monte Carlo check around two explicit query points
           (origin [0, 0] where symmetry dictates [1/3, 1/3, 1/3], and an
           asymmetric point [1.0, 0.5]):
           With N = 500_000 draws and ball radius delta = 0.15, each ball
           contains n_ball >= 1500 samples (SE <= 0.5 / sqrt(1500) ~ 0.013)
           and the analytical posterior gradient across the ball adds at most
           ~0.015 bias; comparing empirical class frequency against the mean of
           p_bayes inside the ball removes the spatial variation bias, leaving
           pure binomial sampling noise bounded by 4.5 * SE_ball.
    """
    d, K, sep = 2, 3, 2.0
    n_samples = 200_000
    X, y, p_bayes = make_gaussian_classes(n=n_samples, d=d, K=K, sep=sep, seed=2026)

    # Row-sum and shape invariants
    assert X.shape == (n_samples, d)
    assert y.shape == (n_samples,)
    assert p_bayes.shape == (n_samples, K)
    np.testing.assert_allclose(np.sum(p_bayes, axis=1), 1.0, atol=PROB_SUM_ATOL)

    # Global ECE of exact Bayes posterior must be near zero (< 0.01 on 200k points)
    assert ece(p_bayes, y, n_bins=15) < 0.01

    # 1. Per-class, per-bin Monte Carlo conditional frequency check
    bin_edges = np.linspace(0.0, 1.0, 11)
    z_sigma = 4.5
    min_bin_count = 200
    checked_bins = 0
    for k in range(K):
        pk = p_bayes[:, k]
        yk = (y == k).astype(np.float64)
        bin_idx = np.clip(np.digitize(pk, bin_edges[1:-1], right=False), 0, 9)
        for b in range(10):
            mask = bin_idx == b
            count = int(np.sum(mask))
            if count < min_bin_count:
                continue
            checked_bins += 1
            mean_analytic = float(np.mean(pk[mask]))
            mean_empirical = float(np.mean(yk[mask]))
            se = float(np.sqrt(np.sum(pk[mask] * (1.0 - pk[mask]))) / count)
            assert abs(mean_empirical - mean_analytic) <= z_sigma * se + 1e-12
    assert checked_bins >= 15

    # 2. Local neighborhood Monte Carlo check at explicit query points
    n_mc = 500_000
    X_mc, y_mc, p_mc = make_gaussian_classes(n=n_mc, d=d, K=K, sep=sep, seed=777)
    means = make_class_means(d=d, K=K, sep=sep)

    # Symmetry at origin: exact analytical posterior must be uniform [1/3, 1/3, 1/3]
    origin = np.zeros((1, d), dtype=np.float64)
    np.testing.assert_allclose(
        bayes_posterior(origin, means),
        np.full((1, K), 1.0 / K),
        atol=1e-12,
    )

    query_points = np.array([[0.0, 0.0], [1.0, 0.5]], dtype=np.float64)
    ball_radius = 0.2
    for q in query_points:
        dists = np.linalg.norm(X_mc - q[None, :], axis=1)
        in_ball = dists <= ball_radius
        n_ball = int(np.sum(in_ball))
        assert n_ball >= 1000
        emp_freq = np.bincount(y_mc[in_ball], minlength=K).astype(np.float64) / n_ball
        mean_p_ball = np.mean(p_mc[in_ball], axis=0)
        se_ball = np.sqrt(np.mean(p_mc[in_ball] * (1.0 - p_mc[in_ball]), axis=0) / n_ball)
        assert np.all(np.abs(emp_freq - mean_p_ball) <= z_sigma * se_ball + 1e-12)


def test_make_gaussian_classes_reproducible_and_validates() -> None:
    """Same seed gives bit-identical arrays; invalid arguments raise ValueError."""
    X1, y1, p1 = make_gaussian_classes(n=50, d=4, K=3, sep=2.0, seed=11)
    X2, y2, p2 = make_gaussian_classes(n=50, d=4, K=3, sep=2.0, seed=11)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)
    np.testing.assert_array_equal(p1, p2)

    with pytest.raises(ValueError):
        make_gaussian_classes(n=0, d=2, K=3, sep=2.0, seed=0)
    with pytest.raises(ValueError):
        make_gaussian_classes(n=10, d=2, K=1, sep=2.0, seed=0)
    with pytest.raises(ValueError):
        make_gaussian_classes(n=10, d=2, K=3, sep=-1.0, seed=0)


def test_make_ood_distance_from_all_class_means() -> None:
    """Every OOD point is at least ``shift`` stds from all class means."""
    d, K, sep, shift = 2, 3, 2.0, 6.0
    means = make_class_means(d=d, K=K, sep=sep)
    X_ood = make_ood(n=1000, d=d, shift=shift, seed=99)

    assert X_ood.shape == (1000, d)
    # Pairwise Euclidean distance (1000, K)
    diffs = X_ood[:, None, :] - means[None, :, :]
    min_dists = np.min(np.linalg.norm(diffs, axis=2), axis=1)
    assert float(np.min(min_dists)) >= shift - 1e-12

    # Determinism check
    X_ood_2 = make_ood(n=1000, d=d, shift=shift, seed=99)
    np.testing.assert_array_equal(X_ood, X_ood_2)
