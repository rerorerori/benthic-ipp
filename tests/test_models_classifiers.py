"""Acceptance tests T3.1-T3.3 and T3.5-T3.7 for M3 probabilistic classifiers.

All tests run strictly on CPU and load model hyperparameters from
``configs/models.yaml`` (docs/specs/03-prob-classifier.md, Sec. 5).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benthic.common.config import load_config
from benthic.models.base import ProbClassifier
from benthic.models.ensemble import DeepEnsemble
from benthic.models.gp import SparseGPClassifier
from benthic.models.logistic import LogisticBaseline
from benthic.models.metrics import (
    PROB_SUM_ATOL,
    accuracy,
    mutual_information,
    nll,
    predictive_entropy,
)
from benthic.models.synthetic import make_gaussian_classes, make_ood

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "models.yaml"
MODEL_NAMES = ("logistic", "ensemble", "gp")

DEFAULT_D = 2
DEFAULT_K = 3
DEFAULT_SEP = 2.0
DEFAULT_N_TRAIN = 2000
DEFAULT_N_TEST = 20_000
DEFAULT_SEED = 42


def _build_model(
    model_name: str,
    cfg: dict[str, Any],
    *,
    n_classes: int = DEFAULT_K,
    seed: int = DEFAULT_SEED,
    batch_size: int | None = None,
) -> ProbClassifier:
    """Instantiate a model on CPU using hyperparameters from ``configs/models.yaml``."""
    mcfg = dict(cfg["models"][model_name])
    if batch_size is not None:
        mcfg["batch_size"] = batch_size

    if model_name == "logistic":
        return LogisticBaseline(n_classes=n_classes, seed=seed, **mcfg)
    if model_name == "ensemble":
        mcfg["device"] = "cpu"
        return DeepEnsemble(n_classes=n_classes, seed=seed, **mcfg)
    if model_name == "gp":
        mcfg["device"] = "cpu"
        return SparseGPClassifier(n_classes=n_classes, seed=seed, **mcfg)
    raise ValueError(f"Unknown model name: {model_name}")


@pytest.fixture(scope="module")
def models_cfg() -> dict[str, Any]:
    """Loaded ``configs/models.yaml`` dictionary."""
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def default_dataset() -> dict[str, np.ndarray]:
    """Default synthetic train, test, and OOD datasets (Spec Sec. 5)."""
    X_train, y_train, _ = make_gaussian_classes(
        n=DEFAULT_N_TRAIN,
        d=DEFAULT_D,
        K=DEFAULT_K,
        sep=DEFAULT_SEP,
        seed=100,
    )
    X_test, y_test, p_bayes = make_gaussian_classes(
        n=DEFAULT_N_TEST,
        d=DEFAULT_D,
        K=DEFAULT_K,
        sep=DEFAULT_SEP,
        seed=101,
    )
    X_ood = make_ood(n=5000, d=DEFAULT_D, shift=6.0, seed=102)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "p_bayes": p_bayes,
        "X_ood": X_ood,
    }


@pytest.fixture(scope="module")
def fitted_default_models(
    models_cfg: dict[str, Any],
    default_dataset: dict[str, np.ndarray],
) -> dict[str, ProbClassifier]:
    """All three models fitted on the default n=2000 training set (CPU)."""
    fitted: dict[str, ProbClassifier] = {}
    for name in MODEL_NAMES:
        model = _build_model(name, models_cfg, n_classes=DEFAULT_K, seed=DEFAULT_SEED)
        ret = model.fit(default_dataset["X_train"], default_dataset["y_train"])
        assert ret is model
        fitted[name] = model
    return fitted


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_t3_1_interface_determinism_and_missing_class(
    model_name: str,
    models_cfg: dict[str, Any],
) -> None:
    """T3.1: Protocol compliance, shapes, row sums, seed determinism, missing class."""
    X_tr, y_tr, _ = make_gaussian_classes(n=120, d=DEFAULT_D, K=DEFAULT_K, sep=DEFAULT_SEP, seed=10)
    X_te, y_te, _ = make_gaussian_classes(n=80, d=DEFAULT_D, K=DEFAULT_K, sep=DEFAULT_SEP, seed=11)

    m1 = _build_model(model_name, models_cfg, n_classes=DEFAULT_K, seed=7)
    m2 = _build_model(model_name, models_cfg, n_classes=DEFAULT_K, seed=7)
    assert isinstance(m1, ProbClassifier)

    m1.fit(X_tr, y_tr)
    m2.fit(X_tr, y_tr)

    p1 = m1.predict_proba(X_te)
    p2 = m2.predict_proba(X_te)
    assert p1.shape == (X_te.shape[0], DEFAULT_K)
    np.testing.assert_allclose(np.sum(p1, axis=1), 1.0, atol=PROB_SUM_ATOL)
    np.testing.assert_allclose(p1, p2, atol=1e-6, rtol=0.0)

    n_samples = 7  # intentionally != default ensemble M=5 to verify cyclic/MC handling
    s1 = m1.predict_proba_samples(X_te, n_samples=n_samples)
    s2 = m2.predict_proba_samples(X_te, n_samples=n_samples)
    assert s1.shape == (n_samples, X_te.shape[0], DEFAULT_K)
    np.testing.assert_allclose(np.sum(s1, axis=-1), 1.0, atol=PROB_SUM_ATOL)
    np.testing.assert_allclose(s1, s2, atol=1e-6, rtol=0.0)

    # Missing class in training labels (remove class 1 completely)
    keep = y_tr != 1
    assert np.any(y_te == 1)
    m_miss = _build_model(model_name, models_cfg, n_classes=DEFAULT_K, seed=7)
    m_miss.fit(X_tr[keep], y_tr[keep])
    p_miss = m_miss.predict_proba(X_te)
    assert p_miss.shape == (X_te.shape[0], DEFAULT_K)
    np.testing.assert_allclose(np.sum(p_miss, axis=1), 1.0, atol=PROB_SUM_ATOL)
    assert np.all(p_miss[:, 1] > 0.0)
    loss_miss = nll(p_miss, y_te)
    assert math.isfinite(loss_miss)

    # Single-class edge case (early IPP steps)
    only_zero = y_tr == 0
    m_one = _build_model(model_name, models_cfg, n_classes=DEFAULT_K, seed=7)
    m_one.fit(X_tr[only_zero], y_tr[only_zero])
    p_one = m_one.predict_proba(X_te)
    assert p_one.shape == (X_te.shape[0], DEFAULT_K)
    np.testing.assert_allclose(np.sum(p_one, axis=1), 1.0, atol=PROB_SUM_ATOL)
    assert math.isfinite(nll(p_one, y_te))


@pytest.mark.parametrize(
    ("model_name", "max_nll_gap"),
    [
        ("logistic", 0.03),
        ("ensemble", 0.05),
        ("gp", 0.05),
    ],
)
def test_t3_2_closeness_to_bayes_optimal(
    model_name: str,
    max_nll_gap: float,
    default_dataset: dict[str, np.ndarray],
    fitted_default_models: dict[str, ProbClassifier],
) -> None:
    """T3.2: Test NLL within 0.03/0.05 of Bayes NLL; accuracy within 0.02 of Bayes acc."""
    X_test = default_dataset["X_test"]
    y_test = default_dataset["y_test"]
    p_bayes = default_dataset["p_bayes"]

    bayes_nll = nll(p_bayes, y_test)
    bayes_acc = accuracy(p_bayes, y_test)

    probs = fitted_default_models[model_name].predict_proba(X_test)
    model_nll = nll(probs, y_test)
    model_acc = accuracy(probs, y_test)

    assert model_nll - bayes_nll <= max_nll_gap, (
        f"{model_name}: NLL={model_nll:.5f}, Bayes={bayes_nll:.5f}, "
        f"gap={model_nll - bayes_nll:.5f} > {max_nll_gap}"
    )
    assert bayes_acc - model_acc <= 0.02, (
        f"{model_name}: acc={model_acc:.5f}, Bayes={bayes_acc:.5f}, "
        f"drop={bayes_acc - model_acc:.5f} > 0.02"
    )


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_t3_3_epistemic_uncertainty_ood_vs_id(
    model_name: str,
    default_dataset: dict[str, np.ndarray],
    fitted_default_models: dict[str, ProbClassifier],
) -> None:
    """T3.3: OOD mean MI >= 3x ID mean MI for ensemble & GP; MI == 0 for logistic."""
    model = fitted_default_models[model_name]
    X_id = default_dataset["X_test"][:5000]
    X_ood = default_dataset["X_ood"]

    n_samples = 64 if model_name == "gp" else 5
    mi_id = mutual_information(model.predict_proba_samples(X_id, n_samples=n_samples))
    mi_ood = mutual_information(model.predict_proba_samples(X_ood, n_samples=n_samples))

    mean_id = float(np.mean(mi_id))
    mean_ood = float(np.mean(mi_ood))

    if model_name == "logistic":
        # Identical posterior samples: MI is mathematically 0 (<= 1e-12 floating-point tol, M0 T0.5)
        s_id = model.predict_proba_samples(X_id, n_samples=n_samples)
        for s in range(1, n_samples):
            np.testing.assert_array_equal(s_id[0], s_id[s])
        assert np.all(mi_id < 1e-12)
        assert np.all(mi_ood < 1e-12)
    else:
        assert mean_id > 0.0
        ratio = mean_ood / mean_id
        assert ratio >= 3.0, (
            f"{model_name}: OOD MI={mean_ood:.6f}, ID MI={mean_id:.6f}, ratio={ratio:.2f} < 3.0"
        )


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_t3_5_low_data_higher_predictive_entropy(
    model_name: str,
    models_cfg: dict[str, Any],
    default_dataset: dict[str, np.ndarray],
    fitted_default_models: dict[str, ProbClassifier],
) -> None:
    """T3.5: Training with n=30 succeeds and yields higher test entropy than n=2000."""
    X_small, y_small, _ = make_gaussian_classes(
        n=30,
        d=DEFAULT_D,
        K=DEFAULT_K,
        sep=DEFAULT_SEP,
        seed=350,
    )
    X_test = default_dataset["X_test"]

    m_small = _build_model(model_name, models_cfg, n_classes=DEFAULT_K, seed=DEFAULT_SEED)
    m_small.fit(X_small, y_small)

    ent_small = float(np.mean(predictive_entropy(m_small.predict_proba(X_test))))
    ent_large = float(
        np.mean(predictive_entropy(fitted_default_models[model_name].predict_proba(X_test)))
    )
    assert ent_small > ent_large, (
        f"{model_name}: H(n=30)={ent_small:.5f} <= H(n=2000)={ent_large:.5f}"
    )


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_t3_6_batched_vs_unbatched_prediction_equivalence(
    model_name: str,
    models_cfg: dict[str, Any],
    fitted_default_models: dict[str, ProbClassifier],
) -> None:
    """T3.6: On 200,000 points, batched and unbatched predict_proba match within 1e-6."""
    n_large = 200_000
    X_large, _, _ = make_gaussian_classes(
        n=n_large,
        d=DEFAULT_D,
        K=DEFAULT_K,
        sep=DEFAULT_SEP,
        seed=360,
    )
    model = fitted_default_models[model_name]
    original_batch_size = model.batch_size
    try:
        model.batch_size = int(models_cfg["models"][model_name]["batch_size"])
        probs_batched = model.predict_proba(X_large)

        model.batch_size = n_large
        probs_unbatched = model.predict_proba(X_large)
    finally:
        model.batch_size = original_batch_size

    assert probs_batched.shape == (n_large, DEFAULT_K)
    np.testing.assert_allclose(probs_batched, probs_unbatched, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_t3_7_cpu_speed_budget_for_ipp(
    model_name: str,
    models_cfg: dict[str, Any],
) -> None:
    """T3.7: Fit (n=500, d=16, K=3) + predict_proba(50,000) on CPU finishes in < 20s."""
    X_tr, y_tr, _ = make_gaussian_classes(n=500, d=16, K=3, sep=DEFAULT_SEP, seed=370)
    X_te, _, _ = make_gaussian_classes(n=50_000, d=16, K=3, sep=DEFAULT_SEP, seed=371)

    model = _build_model(model_name, models_cfg, n_classes=3, seed=DEFAULT_SEED)
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    probs = model.predict_proba(X_te)
    elapsed = time.perf_counter() - t0

    assert probs.shape == (50_000, 3)
    assert elapsed < 20.0, f"{model_name} took {elapsed:.2f}s >= 20.0s on CPU"


def test_gp_clamps_inducing_points_when_n_less_than_m(models_cfg: dict[str, Any]) -> None:
    """When N < n_inducing, SparseGPClassifier sets inducing count to N."""
    X_tr, y_tr, _ = make_gaussian_classes(n=20, d=DEFAULT_D, K=DEFAULT_K, sep=DEFAULT_SEP, seed=501)
    X_te, _, _ = make_gaussian_classes(n=30, d=DEFAULT_D, K=DEFAULT_K, sep=DEFAULT_SEP, seed=502)

    mcfg = dict(models_cfg["models"]["gp"])
    mcfg["device"] = "cpu"
    mcfg["epochs"] = 20
    gp = SparseGPClassifier(n_classes=DEFAULT_K, seed=7, **mcfg)
    assert gp.n_inducing > 20
    gp.fit(X_tr, y_tr)

    assert gp._actual_n_inducing == 20
    probs = gp.predict_proba(X_te)
    assert probs.shape == (30, DEFAULT_K)
    np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=PROB_SUM_ATOL)


def test_ensemble_cyclic_samples_when_n_samples_differs_from_n_members(
    fitted_default_models: dict[str, ProbClassifier],
    default_dataset: dict[str, np.ndarray],
) -> None:
    """DeepEnsemble repeats members cyclically when n_samples != n_members."""
    ens = fitted_default_models["ensemble"]
    assert isinstance(ens, DeepEnsemble)
    X_sub = default_dataset["X_test"][:25]
    samples = ens.predict_proba_samples(X_sub, n_samples=ens.n_members + 2)

    assert samples.shape == (ens.n_members + 2, 25, DEFAULT_K)
    np.testing.assert_array_equal(samples[ens.n_members], samples[0])
    np.testing.assert_array_equal(samples[ens.n_members + 1], samples[1])
