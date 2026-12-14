"""IBV-inspired map-wide expected Bernoulli variance reduction for SparseGPClassifier.

Computes per-cell map-wide variance reduction utility from the variational posterior
covariance of a fitted :class:`benthic.models.gp.SparseGPClassifier` without modifying
``src/benthic/models/gp.py``.

References:
    - Anyosa, Eidsvik & Pizarro (2023), "Adaptive sampling for benthic habitat mapping",
      Computational Statistics & Data Analysis 179:107643 (IBV motivation).
    - docs/specs/05c-ibv.md, Sec. 2 & Sec. 2.1 (delta-method SVGP approximation).
"""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import gpytorch
import numpy as np
import torch

from benthic.common.seed import make_rng
from benthic.ipp.strategies import Belief
from benthic.ipp.world import World
from benthic.models.base import ProbClassifier
from benthic.models.gp import SparseGPClassifier

DEFAULT_IBV_N_REF: int = 1024
DEFAULT_IBV_CHUNK_SIZE: int = 1024
DEFAULT_IBV_TAU_SQ: float = 1.0
IBV_REF_SEED_OFFSET: int = 40_000
_GP_CHOLESKY_JITTER: float = 1e-4
IBV_V2_LAMBDA_SQ: float = math.pi / 8.0
IBV_V2_TAU_SQ_MAX: float = 1e4


def _validate_sparse_gp(model: ProbClassifier) -> SparseGPClassifier:
    """Ensure ``model`` is a fitted :class:`SparseGPClassifier`."""
    if not isinstance(model, SparseGPClassifier):
        raise TypeError(f"IBV utility requires a SparseGPClassifier, got {type(model).__name__}.")
    if model._model is None or model._mean is None or model._std is None:
        raise RuntimeError("SparseGPClassifier must be fitted before computing IBV utility.")
    return model


def sample_reference_indices(
    n_valid: int,
    n_ref: int,
    seed: int,
    refit_index: int,
) -> np.ndarray:
    """Deterministically sample ``min(n_ref, n_valid)`` reference cell indices without replacement.

    # docs/specs/05c-ibv.md, Sec. 2
    """
    if n_valid < 0:
        raise ValueError(f"n_valid must be >= 0, got {n_valid}.")
    if n_ref < 1:
        raise ValueError(f"n_ref must be >= 1, got {n_ref}.")
    if n_valid == 0:
        return np.empty(0, dtype=np.int64)
    m_eff = min(int(n_ref), int(n_valid))
    rng = make_rng(int(seed) + IBV_REF_SEED_OFFSET + int(refit_index))
    return np.sort(rng.choice(int(n_valid), size=m_eff, replace=False).astype(np.int64))


def compute_ibv_utility_from_moments(
    ref_probs: np.ndarray,
    cand_var: np.ndarray,
    cand_ref_cov: np.ndarray,
    tau_sq: float,
) -> np.ndarray:
    """Compute IBV-inspired expected Bernoulli variance reduction in float64.

    Formula (docs/specs/05c-ibv.md, Sec. 2):
        ``u(c) = sum_k sum_{j in R} (p_jk * (1 - p_jk))^2 * Cov_k(c, j)^2 / (Var_k(c) + tau_sq)``

    Args:
        ref_probs: Mean class probabilities at reference cells, shape ``(M, K)``.
        cand_var: Latent posterior variances ``Var_k(c)`` at candidates, shape ``(K, N_c)``.
        cand_ref_cov: Latent posterior covariances ``Cov_k(c, j)``, shape ``(K, N_c, M)``.
        tau_sq: Pseudo-observation Gaussian noise variance ``tau^2 > 0``.

    Returns:
        Non-negative utility vector ``u(c)`` of shape ``(N_c,)``, dtype ``float64``.
    """
    if not (math.isfinite(tau_sq) and tau_sq > 0.0):
        raise ValueError(f"tau_sq must be finite and > 0, got {tau_sq}.")

    p_ref = np.asarray(ref_probs, dtype=np.float64)
    v_cand = np.asarray(cand_var, dtype=np.float64)
    c_mat = np.asarray(cand_ref_cov, dtype=np.float64)

    if p_ref.ndim != 2:
        raise ValueError(f"ref_probs must have shape (M, K), got {p_ref.shape}.")
    m_ref, k_cls = p_ref.shape
    if v_cand.ndim != 2 or v_cand.shape[0] != k_cls:
        raise ValueError(f"cand_var must have shape (K={k_cls}, N_c), got {v_cand.shape}.")
    n_c = v_cand.shape[1]
    if c_mat.shape != (k_cls, n_c, m_ref):
        raise ValueError(
            f"cand_ref_cov must have shape (K={k_cls}, N_c={n_c}, M={m_ref}), got {c_mat.shape}."
        )

    # weights[k, j] = (p_jk * (1 - p_jk))^2
    weights = np.square(p_ref * (1.0 - p_ref)).T  # (K, M)
    numer = np.einsum("km,knm->kn", weights, np.square(c_mat), optimize=True)
    denom = np.maximum(v_cand, 0.0) + float(tau_sq)
    return np.sum(numer / denom, axis=0)


def compute_ibv_v2_utility_from_moments(
    p_ref: np.ndarray,
    var_ref: np.ndarray,
    var_cand: np.ndarray,
    cov: np.ndarray,
    p_cand: np.ndarray,
    *,
    lambda_sq: float = IBV_V2_LAMBDA_SQ,
    tau_sq_max: float = IBV_V2_TAU_SQ_MAX,
) -> np.ndarray:
    """Corrected IBV-inspired utility ``u1(c)`` (docs/specs/05c-ibv.md, Sec. 11.1).

    ``u1(c) = sum_j min( sum_l w_jl Cov_l(c,j)^2 / (Var_l(c) + tau2_cl), sum_k p_jk (1 - p_jk) )``
    with ``w_jl = p_jl^2 [(1 - p_jl)^2 + sum_{k!=l} p_jk^2] / (1 + lambda^2 Var_l(j))`` and
    ``tau2_cl = min(1 / (p_cl (1 - p_cl)), tau_sq_max)``.

    Args:
        p_ref: Reference mean probabilities, ``(M, K)``.
        var_ref: Reference latent variances ``Var_l(j)``, ``(K, M)``.
        var_cand: Candidate latent variances ``Var_l(c)``, ``(K, N_c)``.
        cov: Candidate-reference latent covariances, ``(K, N_c, M)``.
        p_cand: Candidate mean probabilities, ``(N_c, K)``.

    Returns:
        Non-negative ``(N_c,)`` float64 utility.
    """
    pr = np.asarray(p_ref, dtype=np.float64)
    vr = np.asarray(var_ref, dtype=np.float64)
    vc = np.asarray(var_cand, dtype=np.float64)
    cm = np.asarray(cov, dtype=np.float64)
    pc = np.asarray(p_cand, dtype=np.float64)
    if pr.ndim != 2:
        raise ValueError(f"p_ref must have shape (M, K), got {pr.shape}.")
    m_ref, k_cls = pr.shape
    if vr.shape != (k_cls, m_ref):
        raise ValueError(f"var_ref must have shape (K={k_cls}, M={m_ref}), got {vr.shape}.")
    if vc.ndim != 2 or vc.shape[0] != k_cls:
        raise ValueError(f"var_cand must have shape (K={k_cls}, N_c), got {vc.shape}.")
    n_c = vc.shape[1]
    if cm.shape != (k_cls, n_c, m_ref):
        raise ValueError(f"cov must have shape (K={k_cls}, N_c={n_c}, M={m_ref}), got {cm.shape}.")
    if pc.shape != (n_c, k_cls):
        raise ValueError(f"p_cand must have shape (N_c={n_c}, K={k_cls}), got {pc.shape}.")
    if not (math.isfinite(lambda_sq) and lambda_sq >= 0.0):
        raise ValueError(f"lambda_sq must be finite and >= 0, got {lambda_sq}.")

    # Cross-class softmax sensitivity: sum_k J_kl^2 = p_l^2 [(1-p_l)^2 + sum_{k!=l} p_k^2]
    p_sq = np.square(pr)  # (M, K)
    sum_sq = np.sum(p_sq, axis=1, keepdims=True)  # (M, 1)
    sens = p_sq * (np.square(1.0 - pr) + (sum_sq - p_sq))  # (M, K)
    damp = 1.0 + float(lambda_sq) * np.maximum(vr.T, 0.0)  # (M, K)
    w = (sens / damp).T  # (K, M)

    pc_clip = np.clip(pc, 0.0, 1.0)
    pq_c = pc_clip * (1.0 - pc_clip)  # (N_c, K), >= 0
    with np.errstate(divide="ignore"):
        tau_c = np.minimum(1.0 / pq_c, float(tau_sq_max))  # (N_c, K)
    denom = np.maximum(vc, 0.0) + tau_c.T  # (K, N_c)

    term = np.einsum("km,knm->nm", w, np.square(cm) / denom[:, :, None], optimize=True)
    cap = np.sum(pr * (1.0 - pr), axis=1)  # (M,)
    return np.sum(np.minimum(term, cap[None, :]), axis=1)


def _extract_chunk_var_and_cov(
    base_vs: Any,
    x_cand_std_t: torch.Tensor,
    x_ref_std_t: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute full variational posterior Var(c) and Cov(c, R) for one candidate chunk.

    Calls ``base_variational_strategy`` directly without ``fast_pred_var()`` so full
    cross-covariances are returned (docs/specs/05c-ibv.md, Sec. 2.1).
    """
    n_b = int(x_cand_std_t.shape[0])
    x_concat = torch.cat([x_cand_std_t, x_ref_std_t], dim=0)
    with torch.no_grad(), gpytorch.settings.cholesky_jitter(_GP_CHOLESKY_JITTER):
        dist = base_vs(x_concat)
        cov_full = dist.covariance_matrix  # (K, n_b + M, n_b + M)
        var_b = (
            torch.diagonal(cov_full[:, :n_b, :n_b], dim1=-2, dim2=-1)
            .detach()
            .to(dtype=torch.float64)
            .cpu()
            .numpy()
        )
        cov_b = cov_full[:, :n_b, n_b:].detach().to(dtype=torch.float64).cpu().numpy()
    return var_b, cov_b


def extract_svgp_var_and_cov(
    model: ProbClassifier,
    x_cand: np.ndarray,
    x_ref: np.ndarray,
    *,
    chunk_size: int = DEFAULT_IBV_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``Var_k(c)`` and ``Cov_k(c, j)`` from a fitted :class:`SparseGPClassifier`.

    Processes candidates in chunks of ``chunk_size`` over ``[chunk U R]`` without
    ``fast_pred_var()``.

    # docs/specs/05c-ibv.md, Sec. 2.1

    Returns:
        Tuple ``(cand_var, cand_ref_cov)`` with shapes ``(K, N_c)`` and ``(K, N_c, M)``,
        dtype ``float64``.
    """
    gp = _validate_sparse_gp(model)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

    xc = np.asarray(x_cand, dtype=np.float64)
    xr = np.asarray(x_ref, dtype=np.float64)
    if xc.ndim != 2 or xr.ndim != 2 or xc.shape[0] == 0 or xr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D arrays x_cand={xc.shape}, x_ref={xr.shape}.")

    assert gp._model is not None
    base_vs = gp._model.variational_strategy.base_variational_strategy
    xc_std = torch.as_tensor(gp._standardize(xc), dtype=torch.float32, device=gp.device)
    xr_std = torch.as_tensor(gp._standardize(xr), dtype=torch.float32, device=gp.device)

    n_c = xc.shape[0]
    m_r = xr.shape[0]
    k_cls = gp.n_classes
    var_out = np.empty((k_cls, n_c), dtype=np.float64)
    cov_out = np.empty((k_cls, n_c, m_r), dtype=np.float64)

    for start in range(0, n_c, chunk_size):
        end = min(start + chunk_size, n_c)
        var_b, cov_b = _extract_chunk_var_and_cov(base_vs, xc_std[start:end], xr_std)
        var_out[:, start:end] = var_b
        cov_out[:, start:end, :] = cov_b

    return var_out, cov_out


def compute_ibv_map(
    model: ProbClassifier,
    world: World,
    belief: Belief,
    *,
    n_ref: int = DEFAULT_IBV_N_REF,
    tau_sq: float = DEFAULT_IBV_TAU_SQ,
    seed: int = 0,
    refit_index: int = 0,
    chunk_size: int = DEFAULT_IBV_CHUNK_SIZE,
    version: Literal["v1", "v2"] = "v1",
) -> np.ndarray:
    """Compute a full-grid ``(H, W)`` float64 map of IBV-inspired utility ``u(c)``.

    Streams candidate chunks of size ``chunk_size`` so peak memory stays bounded
    to a single ``(K, chunk_size + M, chunk_size + M)`` block.

    # docs/specs/05c-ibv.md, Sec. 2 & Sec. 2.1
    """
    gp = _validate_sparse_gp(model)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    if not (math.isfinite(tau_sq) and tau_sq > 0.0):
        raise ValueError(f"tau_sq must be finite and > 0, got {tau_sq}.")
    if version not in ("v1", "v2"):
        raise ValueError(f"version must be 'v1' or 'v2', got {version!r}.")

    ibv_grid = np.zeros((world.height, world.width), dtype=np.float64)
    valid_rows, valid_cols = np.nonzero(world.valid)
    n_valid = valid_rows.size
    if n_valid == 0:
        return ibv_grid

    ref_idx = sample_reference_indices(
        n_valid=n_valid,
        n_ref=n_ref,
        seed=seed,
        refit_index=refit_index,
    )
    x_valid = world.features[valid_rows, valid_cols]
    x_ref = x_valid[ref_idx]
    ref_probs = np.asarray(belief.probs[valid_rows[ref_idx], valid_cols[ref_idx]], dtype=np.float64)

    assert gp._model is not None
    base_vs = gp._model.variational_strategy.base_variational_strategy
    x_valid_std = torch.as_tensor(gp._standardize(x_valid), dtype=torch.float32, device=gp.device)
    x_ref_std = torch.as_tensor(gp._standardize(x_ref), dtype=torch.float32, device=gp.device)

    u_valid = np.empty(n_valid, dtype=np.float64)
    if version == "v2":
        # Sec. 11.1: Var_l(j) on R via extract_svgp_var_and_cov
        var_ref, _ = extract_svgp_var_and_cov(gp, x_ref, x_ref[:1], chunk_size=chunk_size)
        p_valid = np.asarray(belief.probs[valid_rows, valid_cols], dtype=np.float64)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        var_b, cov_b = _extract_chunk_var_and_cov(base_vs, x_valid_std[start:end], x_ref_std)
        if version == "v1":
            u_valid[start:end] = compute_ibv_utility_from_moments(
                ref_probs=ref_probs,
                cand_var=var_b,
                cand_ref_cov=cov_b,
                tau_sq=tau_sq,
            )
        else:
            u_valid[start:end] = compute_ibv_v2_utility_from_moments(
                p_ref=ref_probs,
                var_ref=var_ref,
                var_cand=var_b,
                cov=cov_b,
                p_cand=p_valid[start:end],
            )

    ibv_grid[valid_rows, valid_cols] = u_valid
    return ibv_grid


class IBVBeliefHook:
    """Callable ``belief_hook`` populating ``belief.extras['ibv']`` and timing each refit.

    # docs/specs/05c-ibv.md, Sec. 2.2 & Sec. 4
    """

    def __init__(
        self,
        *,
        n_ref: int = DEFAULT_IBV_N_REF,
        tau_sq: float = DEFAULT_IBV_TAU_SQ,
        seed: int = 0,
        chunk_size: int = DEFAULT_IBV_CHUNK_SIZE,
        version: Literal["v1", "v2"] = "v1",
    ) -> None:
        self.version = version
        self.n_ref = int(n_ref)
        self.tau_sq = float(tau_sq)
        self.seed = int(seed)
        self.chunk_size = int(chunk_size)
        self.refit_times_s: list[float] = []

    def __call__(
        self,
        model: ProbClassifier,
        world: World,
        belief: Belief,
        refit_index: int,
    ) -> dict[str, np.ndarray]:
        t0 = time.perf_counter()
        ibv_map = compute_ibv_map(
            model=model,
            world=world,
            belief=belief,
            n_ref=self.n_ref,
            tau_sq=self.tau_sq,
            seed=self.seed,
            refit_index=refit_index,
            chunk_size=self.chunk_size,
            version=self.version,
        )
        self.refit_times_s.append(time.perf_counter() - t0)
        return {"ibv": ibv_map}
