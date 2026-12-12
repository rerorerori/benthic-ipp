"""Vectorized NumPy classification, calibration, and uncertainty metrics.

References:
    - Guo et al. (2017), "On Calibration of Modern Neural Networks", ICML.
    - Brier (1950), "Verification of Forecasts Expressed in Terms of Probability".
    - Houlsby et al. (2011), "Bayesian Active Learning for Classification and
      Preference Learning" (BALD mutual information).
    - Shields, Pizarro & Williams (2020), "Towards Adaptive Benthic Habitat
      Mapping", ICRA 2020, Sec. III-B.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

PROB_SUM_ATOL: float = 1e-6
DEFAULT_NLL_EPS: float = 1e-12
DEFAULT_N_BINS: int = 15


class ReliabilityCurve(NamedTuple):
    """Per-bin reliability curve statistics over equal-width confidence bins.

    Attributes:
        conf: Mean predicted confidence per bin (shape ``(n_bins,)``; ``nan`` if empty).
        acc: Empirical accuracy per bin (shape ``(n_bins,)``; ``nan`` if empty).
        count: Number of samples in each bin (shape ``(n_bins,)``, int64).
    """

    conf: np.ndarray
    acc: np.ndarray
    count: np.ndarray


def _validate_probs_array(probs: np.ndarray, expected_ndim: int) -> np.ndarray:
    """Validate a probability array whose last axis sums to 1 within PROB_SUM_ATOL."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != expected_ndim:
        raise ValueError(
            f"Expected a {expected_ndim}D probability array, got shape {arr.shape}."
        )
    if arr.size == 0:
        raise ValueError("Probability array must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Probability array contains NaN or infinite values.")
    if np.any(arr < 0.0) or np.any(arr > 1.0 + PROB_SUM_ATOL):
        raise ValueError("Probabilities must lie in [0, 1].")

    row_sums = np.sum(arr, axis=-1)
    max_dev = float(np.max(np.abs(row_sums - 1.0)))
    if max_dev > PROB_SUM_ATOL:
        raise ValueError(
            f"Probability rows must sum to 1 within {PROB_SUM_ATOL:g}, "
            f"got max deviation {max_dev:.3e}."
        )
    return arr


def _validate_probs_and_targets(
    probs: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate ``probs (N, K)`` and integer class targets ``y (N,)``."""
    p = _validate_probs_array(probs, expected_ndim=2)
    targets = np.asarray(y)
    if targets.ndim != 1:
        raise ValueError(f"Expected 1D target array y, got shape {targets.shape}.")
    if targets.shape[0] != p.shape[0]:
        raise ValueError(
            f"Length mismatch: probs has {p.shape[0]} rows but y has {targets.shape[0]}."
        )
    if targets.dtype == np.bool_ or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError(f"Target labels y must be integers, got dtype {targets.dtype}.")

    n_classes = p.shape[1]
    if np.any((targets < 0) | (targets >= n_classes)):
        raise ValueError(
            f"Target labels must be in [0, {n_classes - 1}], "
            f"got range [{int(np.min(targets))}, {int(np.max(targets))}]."
        )
    return p, targets.astype(np.int64, copy=False)


def _entropy_last_axis(probs: np.ndarray) -> np.ndarray:
    """Compute Shannon entropy ``-sum(p * log(p))`` (nats) along the last axis."""
    positive = probs > 0.0
    safe_p = np.where(positive, probs, 1.0)
    terms = np.where(positive, probs * np.log(safe_p), 0.0)
    ent = -np.sum(terms, axis=-1)
    return np.maximum(ent, 0.0)


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    """Top-1 classification accuracy using argmax class predictions."""
    p, targets = _validate_probs_and_targets(probs, y)
    preds = np.argmax(p, axis=1)
    return float(np.mean(preds == targets))


def macro_f1(probs: np.ndarray, y: np.ndarray, K: int | None = None) -> float:
    """Macro-averaged F1 score across classes present in ``y``.

    Classes with zero ground-truth examples in ``y`` are excluded from the mean.
    """
    p, targets = _validate_probs_and_targets(probs, y)
    num_classes = p.shape[1] if K is None else int(K)
    if num_classes < p.shape[1]:
        raise ValueError(
            f"K ({num_classes}) must be at least probs.shape[1] ({p.shape[1]})."
        )

    preds = np.argmax(p, axis=1)
    tp = np.bincount(targets[preds == targets], minlength=num_classes).astype(np.float64)
    pred_pos = np.bincount(preds, minlength=num_classes).astype(np.float64)
    true_pos = np.bincount(targets, minlength=num_classes).astype(np.float64)

    present = true_pos > 0.0
    # For every present class, pred_pos + true_pos >= true_pos >= 1.0 > 0.
    f1_per_class = (2.0 * tp[present]) / (pred_pos[present] + true_pos[present])
    return float(np.mean(f1_per_class))


def nll(probs: np.ndarray, y: np.ndarray, eps: float = DEFAULT_NLL_EPS) -> float:
    """Mean negative log-likelihood ``-mean(log(clip(p_y, eps, 1)))`` in nats."""
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must lie in (0, 1), got {eps}.")
    p, targets = _validate_probs_and_targets(probs, y)
    p_true = p[np.arange(p.shape[0]), targets]
    value = float(-np.mean(np.log(np.clip(p_true, eps, 1.0))))
    return max(0.0, value)


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score ``mean(sum_k (p_k - 1[y == k])^2)``.

    # Brier 1950
    """
    p, targets = _validate_probs_and_targets(probs, y)
    diff = p.copy()
    diff[np.arange(p.shape[0]), targets] -= 1.0
    return float(np.mean(np.sum(diff * diff, axis=1)))


def reliability_curve(
    probs: np.ndarray,
    y: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
) -> ReliabilityCurve:
    """Compute per-bin confidence, accuracy, and count on equal-width [0, 1] bins.

    Confidence is ``max_k probs[i, k]``. Bins partition ``[0, 1]`` into ``n_bins``
    equal-width intervals ``[e_0, e_1), ..., [e_{M-1}, e_M]`` so that ``1.0`` is
    included in the final bin.

    # Guo et al. 2017, Sec. 2
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    p, targets = _validate_probs_and_targets(probs, y)

    conf = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    correct = (preds == targets).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.searchsorted(bin_edges[1:-1], conf, side="right")

    counts = np.bincount(bin_idx, minlength=n_bins).astype(np.int64)
    conf_sum = np.bincount(bin_idx, weights=conf, minlength=n_bins)
    acc_sum = np.bincount(bin_idx, weights=correct, minlength=n_bins)

    bin_conf = np.full(n_bins, np.nan, dtype=np.float64)
    bin_acc = np.full(n_bins, np.nan, dtype=np.float64)
    non_empty = counts > 0
    bin_conf[non_empty] = conf_sum[non_empty] / counts[non_empty]
    bin_acc[non_empty] = acc_sum[non_empty] / counts[non_empty]

    return ReliabilityCurve(conf=bin_conf, acc=bin_acc, count=counts)


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = DEFAULT_N_BINS) -> float:
    """Expected Calibration Error ``sum_b (n_b / N) * |acc_b - conf_b|``.

    # Guo et al. 2017, Eq. (3)
    """
    curve = reliability_curve(probs, y, n_bins=n_bins)
    non_empty = curve.count > 0
    weights = curve.count[non_empty] / float(np.sum(curve.count))
    return float(np.sum(weights * np.abs(curve.acc[non_empty] - curve.conf[non_empty])))


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    """Per-sample Shannon predictive entropy ``-sum_k p_k log p_k`` (nats)."""
    p = _validate_probs_array(probs, expected_ndim=2)
    return _entropy_last_axis(p)


def mutual_information(probs_samples: np.ndarray) -> np.ndarray:
    """Per-sample epistemic uncertainty (BALD mutual information) in nats.

    Given ``probs_samples`` of shape ``(S, N, K)`` (e.g. ensemble members or MC
    posterior draws), computes ``H[mean_s p_s] - mean_s H[p_s]``.

    # Houlsby et al. 2011 (BALD); Shields et al. 2020, Sec. III-B
    """
    ps = _validate_probs_array(probs_samples, expected_ndim=3)
    mean_probs = np.mean(ps, axis=0)
    h_mean = _entropy_last_axis(mean_probs)
    mean_h = np.mean(_entropy_last_axis(ps), axis=0)
    return np.maximum(h_mean - mean_h, 0.0)
