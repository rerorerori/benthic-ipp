"""Shared interface for probabilistic classifiers (M3) used by the IPP loop (M4).

Every model in ``benthic.models`` implements :class:`ProbClassifier`. The IPP
simulation only depends on this protocol, so M3 and M4 can be developed in
parallel and combined in M5 without code changes.

Conventions (see docs/specs/03-prob-classifier.md, Sec. 2):
    - ``X`` is ``float`` of shape ``(N, D)``; ``y`` is ``int`` of shape ``(N,)`` in
      ``[0, n_classes)``. Pixels with ``ignore_index`` are removed before ``fit``.
    - The number of classes is fixed at construction. Output always has
      ``n_classes`` columns, even if some classes are absent from the training
      labels (common in the early steps of an IPP mission).
    - ``predict_proba_samples`` returns posterior samples ``(S, N, K)``; models
      without epistemic uncertainty repeat their point prediction, giving zero
      mutual information.
    - All randomness comes from the seed given at construction.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ProbClassifier(Protocol):
    """Probabilistic multi-class classifier with posterior samples."""

    n_classes: int

    def fit(self, X: np.ndarray, y: np.ndarray) -> ProbClassifier:
        """Fit from scratch on ``X (N, D)`` and integer labels ``y (N,)``; returns ``self``."""
        ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Posterior predictive class probabilities, shape ``(N, n_classes)``."""
        ...

    def predict_proba_samples(self, X: np.ndarray, n_samples: int) -> np.ndarray:
        """Posterior samples of class probabilities, shape ``(n_samples, N, n_classes)``."""
        ...
