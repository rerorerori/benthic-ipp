"""Deterministic L2-regularized multinomial logistic regression baseline.

Reference:
    - Bishop (2006), "Pattern Recognition and Machine Learning", Sec. 4.3.4.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

_MIN_STD: float = 1e-12
_LOGIT_EPS: float = 1e-12
_FALLBACK_MISSING_PROB: float = 1e-6


class LogisticBaseline:
    """Multi-class L2 logistic regression baseline with zero epistemic uncertainty.

    Handles feature standardization internally (using training statistics only),
    batched inference for large grids, and missing classes during early IPP steps
    via symmetric Laplace/Dirichlet smoothing ``alpha / (N + K * alpha)`` so that
    outputs always have ``n_classes`` columns with strictly positive, finite-NLL
    probabilities.

    # Bishop 2006, Sec. 4.3.4; docs/specs/03-prob-classifier.md, Sec. 3.1
    """

    def __init__(
        self,
        n_classes: int,
        *,
        C: float = 1.0,
        max_iter: int = 500,
        solver: str = "lbfgs",
        missing_class_alpha: float = 1.0,
        batch_size: int = 8192,
        seed: int = 0,
    ) -> None:
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {n_classes}.")
        if C <= 0.0:
            raise ValueError(f"Regularization parameter C must be > 0, got {C}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
        if missing_class_alpha < 0.0:
            raise ValueError(
                f"missing_class_alpha must be >= 0, got {missing_class_alpha}."
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        self.n_classes: int = int(n_classes)
        self.C: float = float(C)
        self.max_iter: int = int(max_iter)
        self.solver: str = str(solver)
        self.missing_class_alpha: float = float(missing_class_alpha)
        self.batch_size: int = int(batch_size)
        self.seed: int = int(seed)

        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._n_features: int = 0
        self._n_train: int = 0
        self._present_classes: np.ndarray | None = None
        self._clf: LogisticRegression | None = None

    def _validate_X(self, X: np.ndarray, *, check_fitted: bool) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D feature array X, got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Feature array X must contain only finite values.")
        if check_fitted:
            if self._mean is None or self._std is None or self._present_classes is None:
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

    def _missing_class_prob(self) -> float:
        if self.missing_class_alpha > 0.0:
            return self.missing_class_alpha / (
                float(self._n_train) + self.n_classes * self.missing_class_alpha
            )
        return _FALLBACK_MISSING_PROB

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticBaseline:
        """Fit logistic regression from scratch on ``X (N, D)`` and ``y (N,)``."""
        x_arr = self._validate_X(X, check_fitted=False)
        y_arr = self._validate_y(y, n_samples=x_arr.shape[0])

        mean = np.mean(x_arr, axis=0)
        std = np.std(x_arr, axis=0)
        std = np.where(std > _MIN_STD, std, 1.0)

        self._mean = mean
        self._std = std
        self._n_features = x_arr.shape[1]
        self._n_train = x_arr.shape[0]
        self._present_classes = np.unique(y_arr)

        if self._present_classes.size == 1:
            self._clf = None
            return self

        x_std = self._standardize(x_arr)
        clf = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            solver=self.solver,
            random_state=self.seed,
        )
        clf.fit(x_std, y_arr)
        self._clf = clf
        return self

    def _predict_batch_proba(self, x_batch: np.ndarray) -> np.ndarray:
        assert self._present_classes is not None
        batch_n = x_batch.shape[0]
        n_present = self._present_classes.size

        if n_present == 1:
            p_miss = self._missing_class_prob()
            out = np.full((batch_n, self.n_classes), p_miss, dtype=np.float64)
            seen_class = int(self._present_classes[0])
            out[:, seen_class] = 1.0 - (self.n_classes - 1) * p_miss
            return out

        assert self._clf is not None
        x_std = self._standardize(x_batch)
        present_probs = np.asarray(self._clf.predict_proba(x_std), dtype=np.float64)

        if n_present == self.n_classes:
            out = present_probs
        else:
            n_missing = self.n_classes - n_present
            p_miss = self._missing_class_prob()
            scale = 1.0 - n_missing * p_miss
            out = np.full((batch_n, self.n_classes), p_miss, dtype=np.float64)
            out[:, self._present_classes] = scale * present_probs

        out /= np.sum(out, axis=1, keepdims=True)
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities in batches, returning shape ``(N, n_classes)``."""
        x_arr = self._validate_X(X, check_fitted=True)
        n_samples = x_arr.shape[0]
        out = np.empty((n_samples, self.n_classes), dtype=np.float64)

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            out[start:end] = self._predict_batch_proba(x_arr[start:end])
        return out

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        """Return batched class logits of shape ``(N, n_classes)`` for calibration."""
        x_arr = self._validate_X(X, check_fitted=True)
        assert self._present_classes is not None

        if self._clf is None or self._present_classes.size < self.n_classes:
            probs = self.predict_proba(x_arr)
            return np.log(np.clip(probs, _LOGIT_EPS, 1.0))

        n_samples = x_arr.shape[0]
        logits = np.empty((n_samples, self.n_classes), dtype=np.float64)
        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            x_std = self._standardize(x_arr[start:end])
            dec = np.asarray(self._clf.decision_function(x_std), dtype=np.float64)
            if self.n_classes == 2 and dec.ndim == 1:
                logits[start:end, 0] = -0.5 * dec
                logits[start:end, 1] = 0.5 * dec
            else:
                logits[start:end] = dec
        return logits

    def predict_proba_samples(self, X: np.ndarray, n_samples: int) -> np.ndarray:
        """Repeat point prediction ``n_samples`` times (epistemic MI = 0)."""
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
        probs = self.predict_proba(X)
        return np.repeat(probs[None, :, :], n_samples, axis=0)
