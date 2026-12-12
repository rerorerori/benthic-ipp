"""Placeholder probabilistic classifier for M4 synthetic IPP tests and demo.

IMPORTANT:
    ``BootstrapLogistic`` is a lightweight CPU reference model used solely within M4
    while M3 probabilistic classifiers (SVGP, DeepEnsemble) are developed in parallel.
    In M5 this placeholder is replaced by M3 models via the shared
    :class:`benthic.models.base.ProbClassifier` protocol.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from benthic.common.seed import make_rng

SCALE_STD_FLOOR: float = 1e-8
LAPLACE_ALPHA: float = 1.0
MAX_SKLEARN_SEED: int = 2**31 - 1


@dataclass(frozen=True)
class _ConstantMember:
    """Fallback member when a bootstrap sample contains fewer than 2 classes."""

    probs: np.ndarray  # shape (K,)

    def predict_full(self, n_rows: int) -> np.ndarray:
        return np.broadcast_to(self.probs[None, :], (n_rows, self.probs.shape[0])).copy()


@dataclass(frozen=True)
class _LogisticMember:
    """Fitted scikit-learn LogisticRegression mapped to full ``K`` class columns."""

    clf: LogisticRegression
    n_classes: int

    def predict_full(self, x_scaled: np.ndarray) -> np.ndarray:
        out = np.zeros((x_scaled.shape[0], self.n_classes), dtype=np.float64)
        sub_probs = self.clf.predict_proba(x_scaled)
        out[:, self.clf.classes_] = sub_probs
        return out


class BootstrapLogistic:
    """Bootstrap ensemble of multinomial logistic regressions (M4 placeholder).

    M5'te M3 modelleriyle (SVGP / DeepEnsemble) değiştirilir.

    Implements :class:`benthic.models.base.ProbClassifier`:
        - Trains ``n_members`` (default 8) logistic regression models on independent
          bootstrap resamples drawn with replacement from ``(X, y)``.
        - Always outputs ``n_classes`` columns even when some classes are absent from
          early IPP training labels.
        - Posterior samples ``predict_proba_samples`` return member probability
          predictions, providing non-zero epistemic uncertainty (mutual information).

    # Efron 1979 (bootstrap); Spec 04, Sec. 6
    """

    def __init__(
        self,
        n_classes: int,
        n_members: int = 8,
        c_reg: float = 1.0,
        max_iter: int = 200,
        seed: int = 0,
    ) -> None:
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {n_classes}.")
        if n_members < 1:
            raise ValueError(f"n_members must be >= 1, got {n_members}.")
        if c_reg <= 0.0:
            raise ValueError(f"c_reg must be positive, got {c_reg}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")

        self.n_classes = int(n_classes)
        self.n_members = int(n_members)
        self.c_reg = float(c_reg)
        self.max_iter = int(max_iter)
        self.seed = int(seed)

        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._members: list[_ConstantMember | _LogisticMember] = []

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        if self._mean is None or self._std is None:
            raise RuntimeError("BootstrapLogistic must be fitted before prediction.")
        return (x - self._mean) / self._std

    def fit(self, X: np.ndarray, y: np.ndarray) -> BootstrapLogistic:
        """Fit ``n_members`` bootstrap logistic models from scratch on ``(X, y)``."""
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if x_arr.ndim != 2:
            raise ValueError(f"Expected 2D X (N, D), got shape {x_arr.shape}.")
        if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
            raise ValueError(f"Expected 1D y matching X rows, got y shape {y_arr.shape}.")

        n_samples_train = x_arr.shape[0]
        if n_samples_train == 0:
            self._mean = np.zeros(x_arr.shape[1], dtype=np.float64)
            self._std = np.ones(x_arr.shape[1], dtype=np.float64)
            uniform = np.full(self.n_classes, 1.0 / self.n_classes, dtype=np.float64)
            self._members = [_ConstantMember(probs=uniform) for _ in range(self.n_members)]
            return self

        if np.any((y_arr < 0) | (y_arr >= self.n_classes)):
            raise ValueError(
                f"Labels y must lie in [0, {self.n_classes - 1}], "
                f"got [{int(np.min(y_arr))}, {int(np.max(y_arr))}]."
            )

        self._mean = np.mean(x_arr, axis=0)
        raw_std = np.std(x_arr, axis=0)
        self._std = np.where(raw_std > SCALE_STD_FLOOR, raw_std, 1.0)
        x_scaled = self._standardize(x_arr)

        rng = make_rng(self.seed)
        members: list[_ConstantMember | _LogisticMember] = []
        for _ in range(self.n_members):
            boot_idx = rng.integers(0, n_samples_train, size=n_samples_train)
            xb = x_scaled[boot_idx]
            yb = y_arr[boot_idx]
            present = np.unique(yb)

            if present.size < 2:
                counts = np.bincount(yb, minlength=self.n_classes).astype(np.float64)
                probs = (counts + LAPLACE_ALPHA) / (
                    float(n_samples_train) + self.n_classes * LAPLACE_ALPHA
                )
                members.append(_ConstantMember(probs=probs))
            else:
                clf = LogisticRegression(
                    C=self.c_reg,
                    max_iter=self.max_iter,
                    random_state=int(rng.integers(0, MAX_SKLEARN_SEED)),
                )
                clf.fit(xb, yb)
                members.append(_LogisticMember(clf=clf, n_classes=self.n_classes))

        self._members = members
        return self

    def predict_proba_samples(self, X: np.ndarray, n_samples: int) -> np.ndarray:
        """Return ``(n_samples, N, n_classes)`` posterior probability samples."""
        if not self._members:
            raise RuntimeError("BootstrapLogistic must be fitted before prediction.")
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

        x_arr = np.asarray(X, dtype=np.float64)
        if x_arr.ndim != 2:
            raise ValueError(f"Expected 2D X (N, D), got shape {x_arr.shape}.")
        n_rows = x_arr.shape[0]
        if n_rows == 0:
            return np.empty((n_samples, 0, self.n_classes), dtype=np.float64)

        x_scaled = self._standardize(x_arr)
        # Predict once per needed unique member, then index deterministically
        unique_needed = min(n_samples, self.n_members)
        member_preds = np.empty((unique_needed, n_rows, self.n_classes), dtype=np.float64)
        for idx in range(unique_needed):
            member = self._members[idx]
            if isinstance(member, _ConstantMember):
                member_preds[idx] = member.predict_full(n_rows)
            else:
                member_preds[idx] = member.predict_full(x_scaled)

        if n_samples == unique_needed:
            return member_preds
        sample_indices = np.arange(n_samples) % self.n_members
        return member_preds[sample_indices]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return posterior predictive mean probabilities, shape ``(N, n_classes)``."""
        samples = self.predict_proba_samples(X, n_samples=self.n_members)
        return np.mean(samples, axis=0)
