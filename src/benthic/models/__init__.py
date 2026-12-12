"""Probabilistic models and calibration metrics."""

from benthic.models.base import ProbClassifier
from benthic.models.calibration import apply_temperature, fit_temperature
from benthic.models.ensemble import DeepEnsemble
from benthic.models.gp import SparseGPClassifier
from benthic.models.logistic import LogisticBaseline
from benthic.models.metrics import (
    PROB_SUM_ATOL,
    ReliabilityCurve,
    accuracy,
    brier,
    ece,
    macro_f1,
    mutual_information,
    nll,
    predictive_entropy,
    reliability_curve,
)
from benthic.models.synthetic import (
    bayes_logits,
    bayes_posterior,
    make_class_means,
    make_gaussian_classes,
    make_ood,
)

__all__ = [
    "PROB_SUM_ATOL",
    "DeepEnsemble",
    "LogisticBaseline",
    "ProbClassifier",
    "ReliabilityCurve",
    "SparseGPClassifier",
    "accuracy",
    "apply_temperature",
    "bayes_logits",
    "bayes_posterior",
    "brier",
    "ece",
    "fit_temperature",
    "macro_f1",
    "make_class_means",
    "make_gaussian_classes",
    "make_ood",
    "mutual_information",
    "nll",
    "predictive_entropy",
    "reliability_curve",
]
