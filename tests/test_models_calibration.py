"""Acceptance and unit tests for temperature scaling calibration (T3.4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from benthic.models.calibration import apply_temperature, fit_temperature
from benthic.models.metrics import PROB_SUM_ATOL, ece, nll
from benthic.models.synthetic import bayes_logits, make_class_means, make_gaussian_classes


def test_t3_4_temperature_scaling_recovers_scale_and_reduces_ece() -> None:
    """T3.4: Overconfident Bayes logits (x3) -> T in [2.7, 3.3] and ECE decreases."""
    d, K, sep = 2, 3, 2.0
    means = make_class_means(d=d, K=K, sep=sep)

    X_val, y_val, _ = make_gaussian_classes(n=5000, d=d, K=K, sep=sep, seed=3401)
    X_test, y_test, _ = make_gaussian_classes(n=20_000, d=d, K=K, sep=sep, seed=3402)

    overconfidence_factor = 3.0
    logits_val_over = overconfidence_factor * bayes_logits(X_val, means)
    logits_test_over = overconfidence_factor * bayes_logits(X_test, means)

    temp = fit_temperature(logits_val_over, y_val)
    assert math.isfinite(temp) and temp > 0.0
    assert abs(temp - overconfidence_factor) <= 0.3

    probs_over = apply_temperature(logits_test_over, 1.0)
    probs_cal = apply_temperature(logits_test_over, temp)

    np.testing.assert_allclose(np.sum(probs_cal, axis=1), 1.0, atol=PROB_SUM_ATOL)
    ece_over = ece(probs_over, y_test)
    ece_cal = ece(probs_cal, y_test)
    assert ece_cal < ece_over
    assert nll(probs_cal, y_test) < nll(probs_over, y_test)


def test_apply_temperature_analytical_values_and_validation() -> None:
    """apply_temperature matches closed-form softmax(z / T) and validates inputs."""
    logits = np.array([[2.0, 0.0], [0.0, 4.0]], dtype=np.float64)
    probs = apply_temperature(logits, temperature=2.0)

    # Hand derivation:
    # Row 0: z/T = [1, 0] -> p_0 = e / (e + 1), p_1 = 1 / (e + 1)
    # Row 1: z/T = [0, 2] -> p_0 = 1 / (1 + e^2), p_1 = e^2 / (1 + e^2)
    e1 = math.exp(1.0)
    e2 = math.exp(2.0)
    expected = np.array(
        [
            [e1 / (e1 + 1.0), 1.0 / (e1 + 1.0)],
            [1.0 / (1.0 + e2), e2 / (1.0 + e2)],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(probs, expected, atol=1e-12, rtol=0.0)

    with pytest.raises(ValueError):
        apply_temperature(logits, temperature=0.0)
    with pytest.raises(ValueError):
        apply_temperature(logits, temperature=-1.0)
    with pytest.raises(ValueError):
        apply_temperature(np.array([1.0, 2.0]), temperature=1.0)
