"""Model factory for M5 real-data IPP experiments (M3 SparseGPClassifier and DeepEnsemble).

# docs/specs/05-experiments.md §3
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from benthic.models.base import ProbClassifier
from benthic.models.ensemble import DeepEnsemble
from benthic.models.gp import SparseGPClassifier


def make_model(
    model_type: str,
    cfg: Mapping[str, Any],
    seed: int,
) -> ProbClassifier:
    """Instantiate a configured M3 ``ProbClassifier`` (``'gp'`` or ``'ensemble'``)."""
    n_classes = int(cfg.get("n_classes", 3))
    mtype = str(model_type).lower()

    if mtype == "gp":
        gcfg = cfg["gp"]
        return SparseGPClassifier(
            n_classes=n_classes,
            n_inducing=int(gcfg["n_inducing"]),
            epochs=int(gcfg["epochs"]),
            lr=float(gcfg["lr"]),
            train_batch_size=int(gcfg["train_batch_size"]),
            n_mc_samples=int(gcfg["n_mc_samples"]),
            num_likelihood_samples=int(gcfg["num_likelihood_samples"]),
            learn_inducing_locations=bool(gcfg["learn_inducing_locations"]),
            kmeans_n_init=int(gcfg["kmeans_n_init"]),
            batch_size=int(gcfg["batch_size"]),
            device=str(gcfg.get("device", "cpu")),
            seed=int(seed),
        )

    if mtype == "ensemble":
        ecfg = cfg["ensemble"]
        return DeepEnsemble(
            n_classes=n_classes,
            n_members=int(ecfg["n_members"]),
            hidden_dims=tuple(int(h) for h in ecfg["hidden_dims"]),
            epochs=int(ecfg["epochs"]),
            lr=float(ecfg["lr"]),
            weight_decay=float(ecfg["weight_decay"]),
            train_batch_size=int(ecfg["train_batch_size"]),
            batch_size=int(ecfg["batch_size"]),
            device=str(ecfg.get("device", "cpu")),
            seed=int(seed),
        )

    raise ValueError(f"Unknown M5 model_type {model_type!r}; expected 'gp' or 'ensemble'.")
