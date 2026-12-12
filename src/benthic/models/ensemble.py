"""Deep ensemble of independently initialized MLPs for epistemic uncertainty.

Reference:
    - Lakshminarayanan, Pritzel & Blundell (2017), "Simple and Scalable
      Predictive Uncertainty Estimation using Deep Ensembles", NeurIPS.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from benthic.common.seed import make_torch_generator

_MIN_STD: float = 1e-12
_LOGIT_EPS: float = 1e-12


def _build_seeded_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    gen: torch.Generator,
) -> nn.Sequential:
    """Construct a ReLU MLP initialized exclusively from ``gen`` (no global RNG)."""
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


def _init_linear_with_generator(layer: nn.Linear, gen: torch.Generator) -> None:
    """Kaiming-uniform weight and bias init using an explicit CPU generator."""
    fan_in = layer.weight.shape[1]
    bound_w = math.sqrt(6.0 / ((1.0 + 5.0) * fan_in))
    bound_b = 1.0 / math.sqrt(fan_in)
    with torch.no_grad():
        layer.weight.uniform_(-bound_w, bound_w, generator=gen)
        if layer.bias is not None:
            layer.bias.uniform_(-bound_b, bound_b, generator=gen)


class DeepEnsemble:
    """Ensemble of ``M`` small MLPs trained with NLL and weight decay.

    # Lakshminarayanan, Pritzel & Blundell 2017 (deep ensembles)
    # docs/specs/03-prob-classifier.md, Sec. 3.2
    """

    def __init__(
        self,
        n_classes: int,
        *,
        n_members: int = 5,
        hidden_dims: Sequence[int] = (64, 64),
        epochs: int = 120,
        lr: float = 1e-2,
        weight_decay: float = 1.0,
        train_batch_size: int = 128,
        batch_size: int = 8192,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {n_classes}.")
        if n_members < 1:
            raise ValueError(f"n_members must be >= 1, got {n_members}.")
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
        self.n_members: int = int(n_members)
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
        self._members: list[nn.Sequential] = []

    def _validate_X(self, X: np.ndarray, *, check_fitted: bool) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D feature array X, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature array X must contain only finite values.")
        if check_fitted:
            if not self._members or self._mean is None or self._std is None:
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

    def fit(self, X: np.ndarray, y: np.ndarray) -> DeepEnsemble:
        """Train ``n_members`` independent MLPs from scratch on ``(X, y)``."""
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

        child_seeds = [
            int(s.generate_state(1, dtype=np.uint32)[0])
            for s in np.random.SeedSequence(self.seed).spawn(self.n_members)
        ]

        loss_fn = nn.CrossEntropyLoss()
        members: list[nn.Sequential] = []

        for member_seed in child_seeds:
            init_gen = make_torch_generator(member_seed, device="cpu")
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
            # MAP Gaussian weight prior: (weight_decay / N) * sum ||W||_2^2
            # Scales regularization inversely with N (matching L2 logistic and GP KL/N)
            # so small-N IPP steps remain calibrated rather than collapsing entropy.
            prior_scale = self.weight_decay / float(n_samples)
            shuffle_gen = make_torch_generator(member_seed ^ 0x9E3779B9, device="cpu")

            for _ in range(self.epochs):
                if n_samples <= self.train_batch_size:
                    optimizer.zero_grad(set_to_none=True)
                    logits = net(x_tensor)
                    loss = loss_fn(logits, y_tensor)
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
                        loss = loss_fn(logits, y_tensor[idx])
                        if prior_scale > 0.0:
                            l2_pen = sum(torch.sum(p * p) for p in weight_params)
                            loss = loss + prior_scale * l2_pen
                        loss.backward()
                        optimizer.step()

            net.eval()
            members.append(net)

        self._members = members
        return self

    def _predict_batch_member_probs(self, x_batch: np.ndarray) -> np.ndarray:
        """Return ``(M, batch_N, K)`` float64 probabilities for a feature batch."""
        x_std = self._standardize(x_batch)
        x_t = torch.as_tensor(x_std, dtype=torch.float32, device=self.device)
        member_probs = np.empty(
            (self.n_members, x_batch.shape[0], self.n_classes),
            dtype=np.float64,
        )
        with torch.inference_mode():
            for m_idx, net in enumerate(self._members):
                logits_f64 = net(x_t).to(dtype=torch.float64)
                probs_f64 = torch.softmax(logits_f64, dim=-1).cpu().numpy()
                member_probs[m_idx] = probs_f64
        return member_probs

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Mean predictive probabilities across ensemble members, shape ``(N, K)``."""
        x_arr = self._validate_X(X, check_fitted=True)
        n_samples = x_arr.shape[0]
        out = np.empty((n_samples, self.n_classes), dtype=np.float64)

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            m_probs = self._predict_batch_member_probs(x_arr[start:end])
            mean_probs = np.mean(m_probs, axis=0)
            mean_probs /= np.sum(mean_probs, axis=1, keepdims=True)
            out[start:end] = mean_probs
        return out

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        """Log predictive probabilities ``log(p_ens)`` so ``T=1`` recovers ``predict_proba``."""
        probs = self.predict_proba(X)
        return np.log(np.clip(probs, _LOGIT_EPS, 1.0))

    def predict_proba_samples(self, X: np.ndarray, n_samples: int) -> np.ndarray:
        """Per-member probability samples of shape ``(n_samples, N, K)``.

        When ``n_samples != n_members``, ensemble members are repeated cyclically
        (``m = s % n_members``) per docs/specs/03-prob-classifier.md, Sec. 3.2.
        """
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
        x_arr = self._validate_X(X, check_fitted=True)
        n_points = x_arr.shape[0]
        member_all = np.empty((self.n_members, n_points, self.n_classes), dtype=np.float64)

        for start in range(0, n_points, self.batch_size):
            end = min(start + self.batch_size, n_points)
            member_all[:, start:end, :] = self._predict_batch_member_probs(x_arr[start:end])

        if n_samples == self.n_members:
            return member_all

        indices = [s % self.n_members for s in range(n_samples)]
        return np.ascontiguousarray(member_all[indices])
