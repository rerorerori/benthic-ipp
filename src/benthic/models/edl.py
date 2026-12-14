"""Evidential Deep Learning (EDL) multi-class classifier implementing ProbClassifier.

References:
    - Sensoy, Kaplan & Kandemir (2018), "Evidential Deep Learning to Quantify
      Classification Uncertainty", NeurIPS, Eq. 4–5.
    - Shen et al. (2024) / Jürgens et al. (2024): vacuity K / sum(alpha) diagnostic.
    - docs/specs/05b-calibration.md, Sec. 4.3.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from benthic.common.seed import make_rng, make_torch_generator

_MIN_STD: float = 1e-12
_KL_ANNEAL_EPOCHS: float = 10.0
_DIRICHLET_SEED_SALT: int = 0x51F15EED


def _init_linear_with_generator(layer: nn.Linear, gen: torch.Generator) -> None:
    """Kaiming-uniform weight and bias init using an explicit CPU generator."""
    fan_in = layer.weight.shape[1]
    bound_w = math.sqrt(6.0 / ((1.0 + 5.0) * fan_in))
    bound_b = 1.0 / math.sqrt(fan_in)
    with torch.no_grad():
        layer.weight.uniform_(-bound_w, bound_w, generator=gen)
        if layer.bias is not None:
            layer.bias.uniform_(-bound_b, bound_b, generator=gen)


def _build_seeded_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    gen: torch.Generator,
) -> nn.Sequential:
    """Construct a ReLU MLP matching DeepEnsemble member architecture."""
    layers: list[nn.Module] = []
    prev_dim = in_dim
    for h_dim in hidden_dims:
        linear = nn.Linear(prev_dim, int(h_dim))
        _init_linear_with_generator(linear, gen)
        layers.append(linear)
        layers.append(nn.ReLU())
        prev_dim = int(h_dim)

    head = nn.Linear(prev_dim, out_dim)
    _init_linear_with_generator(head, gen)
    layers.append(head)
    return nn.Sequential(*layers)


def _dirichlet_kl_to_uniform(alpha_tilde: torch.Tensor) -> torch.Tensor:
    """Exact KL(Dir(alpha_tilde) || Dir(1)) per sample (Sensoy et al. 2018, Appendix)."""
    k = float(alpha_tilde.shape[-1])
    sum_alpha = torch.sum(alpha_tilde, dim=-1, keepdim=True)
    ones = torch.ones_like(alpha_tilde)
    log_b_alpha = torch.sum(torch.lgamma(alpha_tilde), dim=-1) - torch.lgamma(sum_alpha.squeeze(-1))
    log_b_ones = -math.lgamma(k)  # sum(lgamma(1)) - lgamma(K) = -lgamma(K)
    digamma_term = torch.sum(
        (alpha_tilde - ones) * (torch.digamma(alpha_tilde) - torch.digamma(sum_alpha)),
        dim=-1,
    )
    return log_b_ones - log_b_alpha + digamma_term


def _edl_mse_kl_loss(
    logits: torch.Tensor,
    y_targets: torch.Tensor,
    *,
    n_classes: int,
    annealing_coef: float,
) -> torch.Tensor:
    """Sensoy et al. (2018) Eq. 5 expected squared error + annealed KL(Dir(alpha~)||Dir(1))."""
    evidence = F.softplus(logits)
    alpha = evidence + 1.0
    strength = torch.sum(alpha, dim=-1, keepdim=True)
    probs = alpha / strength

    y_onehot = F.one_hot(y_targets, num_classes=n_classes).to(dtype=logits.dtype)
    sq_err = (y_onehot - probs) ** 2
    var_term = probs * (1.0 - probs) / (strength + 1.0)
    err_loss = torch.sum(sq_err + var_term, dim=-1)

    alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
    kl_loss = _dirichlet_kl_to_uniform(alpha_tilde)
    return torch.mean(err_loss + float(annealing_coef) * kl_loss)


class EDLClassifier:
    """Single-pass Evidential Deep Learning classifier with Dirichlet posterior samples.

    # Sensoy, Kaplan & Kandemir 2018, Eq. 4–5; docs/specs/05b-calibration.md, Sec. 4.3
    """

    def __init__(
        self,
        n_classes: int,
        *,
        hidden_dims: Sequence[int] = (64, 64),
        epochs: int = 120,
        lr: float = 1e-2,
        weight_decay: float = 5.0,
        train_batch_size: int = 128,
        batch_size: int = 8192,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {n_classes}.")
        if any(int(h) < 1 for h in hidden_dims):
            raise ValueError(f"All hidden_dims must be >= 1, got {hidden_dims}.")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}.")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")
        if train_batch_size < 1 or batch_size < 1:
            raise ValueError("train_batch_size and batch_size must be >= 1.")

        self.n_classes: int = int(n_classes)
        self.hidden_dims: tuple[int, ...] = tuple(int(h) for h in hidden_dims)
        self.epochs: int = int(epochs)
        self.lr: float = float(lr)
        self.weight_decay: float = float(weight_decay)
        self.train_batch_size: int = int(train_batch_size)
        self.batch_size: int = int(batch_size)
        self.device: torch.device = torch.device(device)
        self.seed: int = int(seed)

        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._n_features: int = 0
        self._net: nn.Sequential | None = None

    def _validate_X(self, X: np.ndarray, *, check_fitted: bool) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D feature array X, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature array X must contain only finite values.")
        if check_fitted:
            if self._net is None or self._mean is None or self._std is None:
                raise RuntimeError("Model must be fitted before calling predict.")
            if arr.shape[1] != self._n_features:
                raise ValueError(
                    f"Expected {self._n_features} features, got {arr.shape[1]}."
                )
        return arr

    def _validate_y(self, y: np.ndarray, n_samples: int) -> np.ndarray:
        targets = np.asarray(y)
        if targets.ndim != 1 or targets.shape[0] != n_samples:
            raise ValueError(
                f"Expected 1D label array y of length {n_samples}, got shape {targets.shape}."
            )
        if targets.dtype == np.bool_ or not np.issubdtype(targets.dtype, np.integer):
            raise ValueError(f"Labels y must have integer dtype, got {targets.dtype}.")
        y_i64 = targets.astype(np.int64, copy=False)
        if np.any((y_i64 < 0) | (y_i64 >= self.n_classes)):
            raise ValueError(f"Labels y must be in [0, {self.n_classes - 1}].")
        return y_i64

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        assert self._mean is not None and self._std is not None
        return (X - self._mean) / self._std

    def fit(self, X: np.ndarray, y: np.ndarray) -> EDLClassifier:
        """Fit a single-pass EDL MLP from scratch on ``(X, y)``."""
        x_arr = self._validate_X(X, check_fitted=False)
        y_arr = self._validate_y(y, n_samples=x_arr.shape[0])

        mean = np.mean(x_arr, axis=0)
        std = np.std(x_arr, axis=0)
        std = np.where(std > _MIN_STD, std, 1.0)
        self._mean = mean
        self._std = std
        self._n_features = x_arr.shape[1]

        x_std = self._standardize(x_arr)
        x_tensor = torch.as_tensor(x_std, dtype=torch.float32, device=self.device)
        y_tensor = torch.as_tensor(y_arr, dtype=torch.long, device=self.device)
        n_samples = x_tensor.shape[0]

        init_gen = make_torch_generator(self.seed, device="cpu")
        net = _build_seeded_mlp(
            in_dim=self._n_features,
            hidden_dims=self.hidden_dims,
            out_dim=self.n_classes,
            gen=init_gen,
        ).to(self.device)
        net.train()

        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)
        weight_params = [
            param for name, param in net.named_parameters() if name.endswith("weight")
        ]
        prior_scale = self.weight_decay / float(n_samples)
        shuffle_gen = make_torch_generator(self.seed ^ 0x9E3779B9, device="cpu")

        for epoch in range(self.epochs):
            anneal = min(1.0, float(epoch) / _KL_ANNEAL_EPOCHS)
            if n_samples <= self.train_batch_size:
                optimizer.zero_grad(set_to_none=True)
                logits = net(x_tensor)
                loss = _edl_mse_kl_loss(
                    logits, y_tensor, n_classes=self.n_classes, annealing_coef=anneal
                )
                if prior_scale > 0.0:
                    l2_pen = sum(torch.sum(p * p) for p in weight_params)
                    loss = loss + prior_scale * l2_pen
                loss.backward()
                optimizer.step()
            else:
                perm = torch.randperm(n_samples, generator=shuffle_gen)
                for start in range(0, n_samples, self.train_batch_size):
                    idx = perm[start : start + self.train_batch_size].to(self.device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = net(x_tensor[idx])
                    loss = _edl_mse_kl_loss(
                        logits, y_tensor[idx], n_classes=self.n_classes, annealing_coef=anneal
                    )
                    if prior_scale > 0.0:
                        l2_pen = sum(torch.sum(p * p) for p in weight_params)
                        loss = loss + prior_scale * l2_pen
                    loss.backward()
                    optimizer.step()

        net.eval()
        self._net = net
        return self

    def predict_alpha(self, X: np.ndarray) -> np.ndarray:
        """Return Dirichlet concentration parameters ``alpha = softplus(z) + 1`` of shape (N, K)."""
        x_arr = self._validate_X(X, check_fitted=True)
        assert self._net is not None
        n_points = x_arr.shape[0]
        out = np.empty((n_points, self.n_classes), dtype=np.float64)

        with torch.inference_mode():
            for start in range(0, n_points, self.batch_size):
                end = min(start + self.batch_size, n_points)
                x_std = self._standardize(x_arr[start:end])
                x_t = torch.as_tensor(x_std, dtype=torch.float32, device=self.device)
                logits = self._net(x_t).to(dtype=torch.float64)
                alpha = F.softplus(logits) + 1.0
                out[start:end] = alpha.cpu().numpy()
        return out

    def predict_vacuity(self, X: np.ndarray) -> np.ndarray:
        """Return evidential vacuity ``K / sum(alpha)`` of shape ``(N,)``."""
        alpha = self.predict_alpha(X)
        return float(self.n_classes) / np.sum(alpha, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return Dirichlet mean probabilities ``alpha / sum(alpha)`` of shape ``(N, K)``."""
        alpha = self.predict_alpha(X)
        probs = alpha / np.sum(alpha, axis=1, keepdims=True)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs

    def predict_proba_samples(self, X: np.ndarray, n_samples: int) -> np.ndarray:
        """Draw ``n_samples`` seeded Dirichlet(alpha) probability samples, shape ``(S, N, K)``."""
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
        alpha = self.predict_alpha(X)  # (N, K)
        rng = make_rng(self.seed ^ _DIRICHLET_SEED_SALT)
        # Vectorized Dirichlet sampling via standard Gamma(alpha, 1) draws
        gamma_draws = rng.gamma(
            shape=alpha[None, :, :],
            scale=1.0,
            size=(int(n_samples), alpha.shape[0], self.n_classes),
        )
        sums = np.sum(gamma_draws, axis=-1, keepdims=True)
        return gamma_draws / sums
