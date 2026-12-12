"""Post-hoc temperature scaling calibration for multi-class logits.

Reference:
    - Guo et al. (2017), "On Calibration of Modern Neural Networks", ICML, Sec. 4.2.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

DEFAULT_T_MIN: float = 1e-3
DEFAULT_T_MAX: float = 1e3
DEFAULT_T_INIT: float = 1.0


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling ``softmax(logits / temperature)`` in float64.

    # Guo et al. 2017, Sec. 4.2

    Args:
        logits: Unnormalized log-probabilities of shape ``(N, K)``.
        temperature: Strictly positive scalar temperature ``T > 0``.

    Returns:
        Calibrated class probabilities of shape ``(N, K)``, dtype ``float64``.
    """
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"Temperature must be finite and > 0, got {temperature}.")

    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(
            f"Expected 2D logits with shape (N >= 1, K >= 2), got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Logits must contain only finite values.")

    scaled = arr / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    return probs


def fit_temperature(
    logits_val: np.ndarray,
    y_val: np.ndarray,
    *,
    t_min: float = DEFAULT_T_MIN,
    t_max: float = DEFAULT_T_MAX,
    t_init: float = DEFAULT_T_INIT,
) -> float:
    """Fit a single positive temperature ``T`` minimizing validation NLL.

    Optimizes ``log_t = log(T)`` via L-BFGS-B with exact analytical gradient.
    Since NLL is convex in ``1 / T > 0``, optimization is deterministic and
    globally convergent.

    # Guo et al. 2017, Sec. 4.2

    Args:
        logits_val: Validation logits of shape ``(N, K)``.
        y_val: Validation integer labels of shape ``(N,)`` in ``[0, K)``.
        t_min: Lower bound on ``T`` (> 0).
        t_max: Upper bound on ``T`` (> ``t_min``).
        t_init: Initial temperature value inside ``[t_min, t_max]``.

    Returns:
        Optimal scalar temperature ``T > 0``.
    """
    logits = np.asarray(logits_val, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError(
            f"Expected 2D logits_val with shape (N >= 1, K >= 2), got shape {logits.shape}."
        )
    if not np.all(np.isfinite(logits)):
        raise ValueError("logits_val must contain only finite values.")

    targets = np.asarray(y_val)
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Expected 1D y_val of length {logits.shape[0]}, got shape {targets.shape}."
        )
    if targets.dtype == np.bool_ or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError(f"y_val must have integer dtype, got {targets.dtype}.")

    n_samples, n_classes = logits.shape
    targets_i64 = targets.astype(np.int64, copy=False)
    if np.any((targets_i64 < 0) | (targets_i64 >= n_classes)):
        raise ValueError(f"y_val labels must lie in [0, {n_classes - 1}].")

    if not (0.0 < t_min < t_max) or not (t_min <= t_init <= t_max):
        raise ValueError(
            f"Invalid temperature bounds/init: t_min={t_min}, t_init={t_init}, t_max={t_max}."
        )

    row_idx = np.arange(n_samples)
    true_logits = logits[row_idx, targets_i64]

    def _nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        log_t = float(params[0])
        inv_t = math.exp(-log_t)
        scaled = logits * inv_t
        max_s = np.max(scaled, axis=1, keepdims=True)
        shifted = scaled - max_s
        exps = np.exp(shifted)
        sum_exp = np.sum(exps, axis=1, keepdims=True)
        log_sum_exp = np.log(sum_exp[:, 0]) + max_s[:, 0]

        loss = float(np.mean(log_sum_exp - scaled[row_idx, targets_i64]))
        probs = exps / sum_exp
        expected_logit = np.sum(probs * logits, axis=1)
        d_loss_d_inv_t = float(np.mean(expected_logit - true_logits))
        d_loss_d_log_t = -inv_t * d_loss_d_inv_t
        return loss, np.array([d_loss_d_log_t], dtype=np.float64)

    result = minimize(
        _nll_and_grad,
        x0=np.array([math.log(t_init)], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(math.log(t_min), math.log(t_max))],
    )
    return float(math.exp(float(result.x[0])))
