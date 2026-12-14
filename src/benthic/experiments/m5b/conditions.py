"""Pre-registered M5b experimental conditions and model factory (extending M5 read-only).

# docs/specs/05b-calibration.md, Sec. 4 & Sec. 10
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from benthic.experiments.m5.models import make_model as make_m5_model
from benthic.models.base import ProbClassifier
from benthic.models.edl import EDLClassifier

M5B_ADAPTIVE_STRATEGIES: tuple[str, ...] = (
    "entropy_greedy",
    "bald_greedy",
    "thesis_hybrid",
)
M5B_ALL_STRATEGIES: tuple[str, ...] = (*M5B_ADAPTIVE_STRATEGIES, "lawnmower")
NZ_STRATEGIES: tuple[str, ...] = ("bald_greedy", "thesis_hybrid", "lawnmower")


@dataclass(frozen=True)
class ConditionSpec:
    """Declarative specification for one M5b experimental condition."""

    code: str
    model_name: str
    plan_temperature: float | str
    obs_flip_prob: float
    strategies: tuple[str, ...]
    priority: int
    description: str


CONDITIONS: dict[str, ConditionSpec] = {
    "T1": ConditionSpec(
        code="T1",
        model_name="gp",
        plan_temperature=1.0,
        obs_flip_prob=0.0,
        strategies=M5B_ALL_STRATEGIES,
        priority=0,
        description="Baseline GP (T=1, reused from M5)",
    ),
    "T05": ConditionSpec(
        code="T05",
        model_name="gp",
        plan_temperature=0.5,
        obs_flip_prob=0.0,
        strategies=M5B_ALL_STRATEGIES,
        priority=1,
        description="Overconfident GP (T=0.5)",
    ),
    "T2": ConditionSpec(
        code="T2",
        model_name="gp",
        plan_temperature=2.0,
        obs_flip_prob=0.0,
        strategies=M5B_ALL_STRATEGIES,
        priority=1,
        description="Underconfident GP (T=2.0)",
    ),
    "CV": ConditionSpec(
        code="CV",
        model_name="gp",
        plan_temperature="cv",
        obs_flip_prob=0.0,
        strategies=M5B_ALL_STRATEGIES,
        priority=1,
        description="In-mission trajectory-block CV recalibration (GP)",
    ),
    "OR": ConditionSpec(
        code="OR",
        model_name="gp",
        plan_temperature="oracle",
        obs_flip_prob=0.0,
        strategies=M5B_ALL_STRATEGIES,
        priority=2,
        description="Oracle temperature upper bound (GP)",
    ),
    "NZ10": ConditionSpec(
        code="NZ10",
        model_name="gp",
        plan_temperature=1.0,
        obs_flip_prob=0.1,
        strategies=NZ_STRATEGIES,
        priority=3,
        description="Observation label noise 10% (GP)",
    ),
    "NZ20": ConditionSpec(
        code="NZ20",
        model_name="gp",
        plan_temperature=1.0,
        obs_flip_prob=0.2,
        strategies=NZ_STRATEGIES,
        priority=3,
        description="Observation label noise 20% (GP)",
    ),
    "EDL": ConditionSpec(
        code="EDL",
        model_name="edl",
        plan_temperature=1.0,
        obs_flip_prob=0.0,
        strategies=M5B_ALL_STRATEGIES,
        priority=4,
        description="Single-pass Evidential Deep Learning (T=1)",
    ),
    "ENS-T05": ConditionSpec(
        code="ENS-T05",
        model_name="ensemble",
        plan_temperature=0.5,
        obs_flip_prob=0.0,
        strategies=M5B_ALL_STRATEGIES,
        priority=5,
        description="Overconfident DeepEnsemble (T=0.5)",
    ),
    "ENS-T2": ConditionSpec(
        code="ENS-T2",
        model_name="ensemble",
        plan_temperature=2.0,
        obs_flip_prob=0.0,
        strategies=M5B_ALL_STRATEGIES,
        priority=5,
        description="Underconfident DeepEnsemble (T=2.0)",
    ),
}

PRIORITY_ORDER: tuple[str, ...] = (
    "T05",
    "T2",
    "CV",
    "OR",
    "NZ10",
    "NZ20",
    "EDL",
    "ENS-T05",
    "ENS-T2",
)


def get_condition(code: str) -> ConditionSpec:
    """Lookup a pre-registered M5b :class:`ConditionSpec` by canonical code."""
    if code not in CONDITIONS:
        raise ValueError(
            f"Unknown M5b condition {code!r}; expected one of {tuple(CONDITIONS.keys())}."
        )
    return CONDITIONS[code]


def make_m5b_model(
    model_type: str,
    cfg: Mapping[str, Any],
    seed: int,
) -> ProbClassifier:
    """Instantiate a configured M5b classifier (``'gp'``, ``'ensemble'``, or ``'edl'``)."""
    mtype = str(model_type).lower()
    if mtype == "edl":
        ecfg = cfg["edl"]
        return EDLClassifier(
            n_classes=int(cfg.get("n_classes", 3)),
            hidden_dims=tuple(int(h) for h in ecfg["hidden_dims"]),
            epochs=int(ecfg["epochs"]),
            lr=float(ecfg["lr"]),
            weight_decay=float(ecfg["weight_decay"]),
            train_batch_size=int(ecfg["train_batch_size"]),
            batch_size=int(ecfg["batch_size"]),
            device=str(ecfg.get("device", "cpu")),
            seed=int(seed),
        )
    return make_m5_model(model_type, cfg, seed=seed)
