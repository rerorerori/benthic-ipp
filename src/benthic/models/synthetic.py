"""Synthetic Gaussian mixture data with analytical Bayes posterior and OOD sampling.

Used for unit tests and calibration benchmarks of M3 probabilistic classifiers
(docs/specs/03-prob-classifier.md, Sec. 4).

Mathematical setup:
    - Equal class priors: P(y = k) = 1 / K for k in {0, ..., K - 1}.
    - Shared identity covariance: p(x | y = k) = N(x; mu_k, I_d).
    - Exact Bayes log-posterior up to an additive constant:
        logit_k(x) = mu_k^T x - 0.5 * ||mu_k||_2^2
      # Bishop 2006, Sec. 4.2.1 (linear discriminant / softmax posterior)
"""

from __future__ import annotations

import math

import numpy as np

from benthic.common.seed import make_rng

DEFAULT_SEP: float = 2.0
_MIN_DIRECTION_NORM: float = 1e-12


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax in float64."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def make_class_means(d: int, K: int, sep: float) -> np.ndarray:
    """Construct deterministic class mean vectors scaled by ``sep``.

    For ``d == 1``, places ``K`` means symmetrically spaced by ``sep`` around 0.
    For ``d >= 2``, places ``K`` means on a regular ``K``-gon of radius ``sep``
    in the first two coordinates and zero in the remaining ``d - 2`` coordinates.

    Args:
        d: Feature dimensionality (>= 1).
        K: Number of classes (>= 2).
        sep: Positive mean scale parameter (standard deviations, since Sigma = I).

    Returns:
        Array of shape ``(K, d)`` in ``float64``.
    """
    if d < 1:
        raise ValueError(f"Feature dimension d must be >= 1, got {d}.")
    if K < 2:
        raise ValueError(f"Number of classes K must be >= 2, got {K}.")
    if not (math.isfinite(sep) and sep > 0.0):
        raise ValueError(f"Separation sep must be finite and > 0, got {sep}.")

    means = np.zeros((K, d), dtype=np.float64)
    if d == 1:
        offsets = np.arange(K, dtype=np.float64) - 0.5 * (K - 1)
        means[:, 0] = sep * offsets
        return means

    angles = (2.0 * math.pi / K) * np.arange(K, dtype=np.float64)
    means[:, 0] = sep * np.cos(angles)
    means[:, 1] = sep * np.sin(angles)
    return means


def bayes_logits(X: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Compute exact Bayes log-posterior logits for equal-prior isotropic Gaussians.

    # Bishop 2006, Sec. 4.2.1

    Args:
        X: Input points of shape ``(N, d)``.
        means: Class means of shape ``(K, d)``.

    Returns:
        Logits of shape ``(N, K)`` in ``float64``.
    """
    x_arr = np.asarray(X, dtype=np.float64)
    m_arr = np.asarray(means, dtype=np.float64)
    if x_arr.ndim != 2 or m_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays X and means, got shapes {x_arr.shape} and {m_arr.shape}."
        )
    if x_arr.shape[1] != m_arr.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: X has {x_arr.shape[1]}, means has {m_arr.shape[1]}."
        )
    sq_norms = 0.5 * np.sum(m_arr * m_arr, axis=1)  # (K,)
    return x_arr @ m_arr.T - sq_norms[None, :]


def bayes_posterior(X: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Compute exact analytical Bayes class posterior ``P(y = k | x)``."""
    return _stable_softmax(bayes_logits(X, means))


def make_gaussian_classes(
    n: int,
    d: int,
    K: int,
    sep: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample an equal-prior, shared-identity-covariance Gaussian mixture.

    # docs/specs/03-prob-classifier.md, Sec. 4; Bishop 2006, Sec. 4.2.1

    Args:
        n: Number of samples (>= 1).
        d: Feature dimensionality (>= 1).
        K: Number of classes (>= 2).
        sep: Scale of class means (in standard deviation units, Sigma = I).
        seed: Random seed for reproducible sampling.

    Returns:
        Tuple ``(X, y, p_bayes)`` where:
            - ``X`` has shape ``(n, d)``, dtype ``float64``.
            - ``y`` has shape ``(n,)``, dtype ``int64`` in ``[0, K)``.
            - ``p_bayes`` has shape ``(n, K)``, dtype ``float64`` (exact posterior).
    """
    if n < 1:
        raise ValueError(f"Number of samples n must be >= 1, got {n}.")

    means = make_class_means(d=d, K=K, sep=sep)
    rng = make_rng(seed)

    y = rng.integers(0, K, size=n, dtype=np.int64)
    X = means[y] + rng.standard_normal(size=(n, d))
    p_bayes = bayes_posterior(X, means)
    return X, y, p_bayes


def make_ood(
    n: int,
    d: int,
    shift: float,
    seed: int,
    *,
    means: np.ndarray | None = None,
    base_radius: float = DEFAULT_SEP,
) -> np.ndarray:
    """Sample out-of-distribution points at least ``shift`` stds from all class means.

    Draws isotropic unit directions on the sphere ``S^{d-1}`` and places points at
    radii ``r >= r_max + shift`` where ``r_max`` is the maximum Euclidean norm of
    the class means (``base_radius`` when ``means`` is not provided). By the
    reverse triangle inequality, ``||x - mu_k||_2 >= ||x||_2 - ||mu_k||_2 >= shift``
    for every class mean ``mu_k``.

    Args:
        n: Number of OOD points (>= 1).
        d: Feature dimensionality (>= 1).
        shift: Minimum distance (in std units) from every class mean (> 0).
        seed: Random seed.
        means: Optional class means ``(K, d)`` to determine exact ``r_max``.
        base_radius: Fallback maximum class-mean norm when ``means`` is ``None``.

    Returns:
        OOD feature array ``X_ood`` of shape ``(n, d)``, dtype ``float64``.
    """
    if n < 1:
        raise ValueError(f"Number of samples n must be >= 1, got {n}.")
    if d < 1:
        raise ValueError(f"Feature dimension d must be >= 1, got {d}.")
    if not (math.isfinite(shift) and shift > 0.0):
        raise ValueError(f"Shift must be finite and > 0, got {shift}.")

    if means is not None:
        m_arr = np.asarray(means, dtype=np.float64)
        if m_arr.ndim != 2 or m_arr.shape[1] != d:
            raise ValueError(f"means must have shape (K, {d}), got {m_arr.shape}.")
        r_max = float(np.max(np.linalg.norm(m_arr, axis=1)))
    else:
        if not (math.isfinite(base_radius) and base_radius >= 0.0):
            raise ValueError(f"base_radius must be finite and >= 0, got {base_radius}.")
        r_max = float(base_radius)

    rng = make_rng(seed)
    if d == 1:
        directions = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n, 1))
    else:
        raw = rng.standard_normal(size=(n, d))
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        degenerate = (norms[:, 0] < _MIN_DIRECTION_NORM)
        if np.any(degenerate):
            raw[degenerate] = 0.0
            raw[degenerate, 0] = 1.0
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
        directions = raw / norms

    radial_jitter = np.abs(rng.standard_normal(size=(n, 1)))
    radii = r_max + shift + radial_jitter
    return radii * directions
