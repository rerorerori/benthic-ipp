"""Acceptance and unit tests for calibration metrics and reliability plots (M0)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure
from sklearn.metrics import f1_score

from benthic.common import make_rng
from benthic.models.metrics import (
    accuracy,
    brier,
    ece,
    macro_f1,
    mutual_information,
    nll,
    predictive_entropy,
    reliability_curve,
)
from benthic.viz import plot_reliability_diagram


def test_t0_1_perfect_predictions() -> None:
    """T0.1: Perfect one-hot predictions yield acc=1, NLL<1e-9, Brier=0, ECE=0."""
    y = np.array([0, 1, 2, 0, 2], dtype=np.int64)
    probs = np.eye(3, dtype=np.float64)[y]

    assert accuracy(probs, y) == 1.0
    assert nll(probs, y) < 1e-9
    assert brier(probs, y) == 0.0
    assert ece(probs, y) == 0.0


@pytest.mark.parametrize("num_classes", [2, 5, 7])
def test_t0_2_uniform_distribution(num_classes: int) -> None:
    """T0.2: Uniform distribution over K classes has NLL=log(K) and H=log(K)."""
    n_samples = 12
    probs = np.full((n_samples, num_classes), 1.0 / num_classes, dtype=np.float64)
    y = np.arange(n_samples, dtype=np.int64) % num_classes

    expected = math.log(num_classes)
    assert nll(probs, y) == pytest.approx(expected, rel=1e-12, abs=0.0)
    ent = predictive_entropy(probs)
    assert ent.shape == (n_samples,)
    np.testing.assert_allclose(ent, expected, rtol=1e-12, atol=0.0)


def test_t0_3_ece_hand_calculation() -> None:
    """T0.3: Hand-calculated ECE on 4 samples with 2 equal-width bins [0, 0.5), [0.5, 1.0].

    Hand derivation (N = 4, K = 3, n_bins = 2):
      - Sample 0: p = [0.4, 0.3, 0.3], y = 0 -> pred = 0, conf = 0.4, correct = 1 -> Bin 0
      - Sample 1: p = [0.3, 0.4, 0.3], y = 2 -> pred = 1, conf = 0.4, correct = 0 -> Bin 0
      - Sample 2: p = [0.8, 0.1, 0.1], y = 0 -> pred = 0, conf = 0.8, correct = 1 -> Bin 1
      - Sample 3: p = [0.1, 0.6, 0.3], y = 0 -> pred = 1, conf = 0.6, correct = 0 -> Bin 1

      Bin 0 ([0.0, 0.5)):
        n_0 = 2
        conf_0 = (0.4 + 0.4) / 2 = 0.4
        acc_0  = (1 + 0) / 2     = 0.5
        term_0 = (2 / 4) * |0.5 - 0.4| = 0.5 * 0.1 = 0.05

      Bin 1 ([0.5, 1.0]):
        n_1 = 2
        conf_1 = (0.8 + 0.6) / 2 = 0.7
        acc_1  = (1 + 0) / 2     = 0.5
        term_1 = (2 / 4) * |0.5 - 0.7| = 0.5 * 0.2 = 0.10

      ECE = term_0 + term_1 = 0.05 + 0.10 = 0.15
    """
    probs = np.array(
        [
            [0.4, 0.3, 0.3],
            [0.3, 0.4, 0.3],
            [0.8, 0.1, 0.1],
            [0.1, 0.6, 0.3],
        ],
        dtype=np.float64,
    )
    y = np.array([0, 2, 0, 0], dtype=np.int64)

    curve = reliability_curve(probs, y, n_bins=2)
    np.testing.assert_array_equal(curve.count, np.array([2, 2], dtype=np.int64))
    np.testing.assert_allclose(curve.conf, np.array([0.4, 0.7]), atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(curve.acc, np.array([0.5, 0.5]), atol=1e-12, rtol=0.0)

    expected_ece = 0.15
    assert ece(probs, y, n_bins=2) == pytest.approx(expected_ece, abs=1e-12, rel=0.0)


def test_t0_4_calibrated_vs_overconfident_synthetic() -> None:
    """T0.4: Calibrated Bernoulli draws yield ECE < 0.01; sharpened yields ECE > 0.05."""
    rng = make_rng(2026)
    n_samples = 200_000
    p1 = rng.uniform(0.0, 1.0, size=n_samples)
    y = (rng.uniform(0.0, 1.0, size=n_samples) < p1).astype(np.int64)

    probs_cal = np.column_stack([1.0 - p1, p1])
    ece_cal = ece(probs_cal, y, n_bins=15)

    eps = 1e-12
    p1_clipped = np.clip(p1, eps, 1.0 - eps)
    logits = np.log(p1_clipped / (1.0 - p1_clipped))
    p1_over = 1.0 / (1.0 + np.exp(-3.0 * logits))
    probs_over = np.column_stack([1.0 - p1_over, p1_over])
    ece_over = ece(probs_over, y, n_bins=15)

    assert ece_cal < 0.01
    assert ece_over > 0.05


def test_t0_5_mutual_information() -> None:
    """T0.5: Identical samples give MI=0 (<1e-12); [1,0] and [0,1] give MI=log(2)."""
    base = np.array([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5]], dtype=np.float64)
    identical = np.stack([base, base, base, base], axis=0)
    mi_zero = mutual_information(identical)
    assert mi_zero.shape == (3,)
    assert np.all(mi_zero < 1e-12)
    assert np.all(mi_zero >= 0.0)

    disagree = np.array(
        [
            [[1.0, 0.0]],
            [[0.0, 1.0]],
        ],
        dtype=np.float64,
    )
    mi_max = mutual_information(disagree)
    assert mi_max.shape == (1,)
    assert mi_max[0] == pytest.approx(math.log(2.0), rel=1e-12, abs=1e-12)


def test_t0_6_make_rng_reproducibility() -> None:
    """T0.6: make_rng(7) called twice produces identical random sequences."""
    seq1 = make_rng(7).normal(size=100)
    seq2 = make_rng(7).normal(size=100)
    np.testing.assert_array_equal(seq1, seq2)


def test_t0_7_macro_f1_matches_sklearn() -> None:
    """T0.7: macro_f1 matches sklearn f1_score(average='macro') on 1000 samples, K=5."""
    rng = make_rng(7)
    n_samples = 1000
    num_classes = 5

    raw = rng.dirichlet(np.ones(num_classes), size=n_samples)
    y = rng.integers(0, num_classes, size=n_samples)
    preds = np.argmax(raw, axis=1)

    expected = float(f1_score(y, preds, average="macro"))
    measured = macro_f1(raw, y, K=num_classes)
    assert measured == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_macro_f1_excludes_absent_class() -> None:
    """Classes with zero ground-truth samples in y are excluded from macro_f1."""
    # Class 2 has no true samples (y contains only 0 and 1).
    # Class 0: TP=2, FP=0, FN=0 -> F1 = 1.0
    # Class 1: TP=1, FP=0, FN=1 -> F1 = 2*1 / (2*1 + 0 + 1) = 2/3
    # Expected macro F1 over present classes {0, 1} = (1.0 + 2/3) / 2 = 5/6
    probs = np.array(
        [
            [0.9, 0.1, 0.0],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],  # true=1, pred=2 (false negative for class 1, FP for absent class 2)
        ],
        dtype=np.float64,
    )
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    assert macro_f1(probs, y, K=3) == pytest.approx(5.0 / 6.0, abs=1e-12)


def test_probs_row_sum_validation() -> None:
    """Probability rows deviating from sum=1 by >1e-6 raise ValueError."""
    bad_probs = np.array([[0.6, 0.6], [0.5, 0.5]], dtype=np.float64)
    y = np.array([0, 1], dtype=np.int64)

    for fn in (accuracy, brier, ece, nll):
        with pytest.raises(ValueError, match="sum to 1"):
            fn(bad_probs, y)

    with pytest.raises(ValueError, match="sum to 1"):
        predictive_entropy(bad_probs)

    with pytest.raises(ValueError, match="sum to 1"):
        mutual_information(bad_probs[None, :, :])

    # Small floating-point drift within 1e-6 is accepted.
    tolerable = np.array([[0.5 + 5e-7, 0.5], [0.3, 0.7 - 5e-7]], dtype=np.float64)
    assert accuracy(tolerable, y) == 1.0


def test_reliability_last_bin_includes_one() -> None:
    """Confidence equal to 1.0 falls into the last bin."""
    probs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    y = np.array([0, 1], dtype=np.int64)
    curve = reliability_curve(probs, y, n_bins=5)
    assert curve.count[-1] == 2
    assert int(np.sum(curve.count[:-1])) == 0
    assert curve.conf[-1] == pytest.approx(1.0)
    assert curve.acc[-1] == pytest.approx(1.0)


def test_plot_reliability_diagram_returns_figure_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """plot_reliability_diagram returns a Figure with ECE in title and writes no files."""
    monkeypatch.chdir(tmp_path)
    probs = np.array(
        [
            [0.8, 0.2],
            [0.3, 0.7],
            [0.9, 0.1],
            [0.4, 0.6],
        ],
        dtype=np.float64,
    )
    y = np.array([0, 1, 0, 0], dtype=np.int64)

    fig = plot_reliability_diagram(probs, y, n_bins=5, title="Test Model")
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    assert "ECE =" in fig.axes[0].get_title()
    assert list(tmp_path.iterdir()) == []
