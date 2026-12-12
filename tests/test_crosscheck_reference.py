"""Cross-checks of our metrics, acquisition scores and terrain features.

Each test compares an implementation in ``benthic`` with an independent reference:
- scikit-learn (NLL, Brier) and torchmetrics (top-label ECE), when installed;
- BaaL (predictive entropy, BALD), when installed;
- brute-force loops written directly from the paper definitions (VRM, BPI);
- closed-form values on analytic surfaces (Horn slope/aspect, VRM, BPI on planes).

Optional libraries live in the ``crosscheck`` dependency group:
    uv run --group crosscheck pytest tests/test_crosscheck_reference.py
Without them the library tests are skipped and the brute-force tests still run.
"""

from __future__ import annotations

import numpy as np
import pytest

from benthic.features.terrain import (
    compute_bpi,
    compute_horn_slope_aspect,
    compute_vrm,
)
from benthic.models.metrics import (
    brier,
    ece,
    mutual_information,
    nll,
    predictive_entropy,
)

K = 3


def _random_probs(rng: np.random.Generator, n: int, k: int = K, sharp: float = 2.0) -> np.ndarray:
    logits = sharp * rng.standard_normal((n, k))
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def _random_samples(rng: np.random.Generator, s: int, n: int, k: int = K) -> np.ndarray:
    """Predictive samples of shape (S, N, K) with a shared mean and per-sample noise."""
    base = 1.5 * rng.standard_normal((1, n, k))
    logits = base + rng.gamma(1.0, 1.0, size=(1, n, 1)) * rng.standard_normal((s, n, k))
    p = np.exp(logits - logits.max(axis=2, keepdims=True))
    return p / p.sum(axis=2, keepdims=True)


# --------------------------------------------------------------------------- #
# Proper scoring rules and calibration error
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nll_matches_sklearn_log_loss(seed: int) -> None:
    sk_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(seed)
    p = _random_probs(rng, 500)
    y = rng.integers(0, K, 500)
    ref = sk_metrics.log_loss(y, p, labels=list(range(K)))
    assert nll(p, y) == pytest.approx(ref, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_brier_matches_sklearn_multiclass(seed: int) -> None:
    sk_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(seed)
    p = _random_probs(rng, 500)
    y = rng.integers(0, K, 500)
    # scale_by_half=False gives the original Brier (1950) sum over classes.
    ref = sk_metrics.brier_score_loss(y, p, labels=list(range(K)), scale_by_half=False)
    assert brier(p, y) == pytest.approx(ref, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize(("seed", "n_bins"), [(0, 15), (1, 15), (2, 10), (3, 20)])
def test_ece_matches_torchmetrics_top_label_l1(seed: int, n_bins: int) -> None:
    torch = pytest.importorskip("torch")
    tm_cls = pytest.importorskip("torchmetrics.classification")
    rng = np.random.default_rng(seed)
    p = _random_probs(rng, 2000, sharp=1.0 + seed)
    y = rng.integers(0, K, 2000)
    metric = tm_cls.MulticlassCalibrationError(num_classes=K, n_bins=n_bins, norm="l1")
    ref = float(metric(torch.from_numpy(p).float(), torch.from_numpy(y)))
    # torchmetrics works in float32; agreement to ~1e-6 is expected.
    assert ece(p, y, n_bins=n_bins) == pytest.approx(ref, abs=2e-6)


# --------------------------------------------------------------------------- #
# Acquisition scores
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", [0, 1])
def test_entropy_and_bald_match_baal(seed: int) -> None:
    heuristics = pytest.importorskip("baal.active.heuristics")
    rng = np.random.default_rng(seed)
    samples = _random_samples(rng, s=16, n=400)  # (S, N, K)
    baal_input = np.transpose(samples, (1, 2, 0))  # BaaL expects (N, C, iterations)

    ours_bald = mutual_information(samples)
    ref_bald = heuristics.BALD().get_uncertainties(baal_input)
    np.testing.assert_allclose(ours_bald, ref_bald, rtol=1e-5, atol=1e-6)

    ours_ent = predictive_entropy(samples.mean(axis=0))
    ref_ent = heuristics.Entropy().get_uncertainties(baal_input)
    np.testing.assert_allclose(ours_ent, ref_ent, rtol=1e-5, atol=1e-6)

    # Same ranking is what the planners actually consume.
    top = 40
    assert set(np.argsort(-ours_bald)[:top]) == set(np.argsort(-ref_bald)[:top])


def test_bald_is_zero_when_samples_agree() -> None:
    rng = np.random.default_rng(0)
    p = _random_probs(rng, 100)
    samples = np.repeat(p[None], 8, axis=0)
    np.testing.assert_allclose(mutual_information(samples), 0.0, atol=1e-12)


# --------------------------------------------------------------------------- #
# Terrain features: brute-force references from the paper definitions
# --------------------------------------------------------------------------- #


def _random_surface(
    rng: np.random.Generator, h: int = 41, w: int = 37
) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w]
    z = -50.0 + 0.3 * xx - 0.2 * yy + 2.0 * np.sin(xx / 3.0) * np.cos(yy / 4.0)
    z = z + 0.5 * rng.standard_normal((h, w))
    valid = rng.random((h, w)) > 0.1  # 10% nodata holes
    valid[15:20, 10:14] = False  # a contiguous gap
    return z, valid


def _brute_vrm(slope, a_sin, a_cos, valid, r, min_frac):
    h, w = slope.shape
    out = np.full((h, w), np.nan)
    offs = [
        (dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= r * r
    ]
    ok_n = valid & np.isfinite(slope) & np.isfinite(a_sin) & np.isfinite(a_cos)
    for i in range(h):
        for j in range(w):
            if not ok_n[i, j]:
                continue
            sx = sy = sz = 0.0
            n = 0
            for dy, dx in offs:
                ii, jj = i + dy, j + dx
                if 0 <= ii < h and 0 <= jj < w and ok_n[ii, jj]:
                    s = slope[ii, jj]
                    sx += np.sin(s) * a_sin[ii, jj]
                    sy += np.sin(s) * a_cos[ii, jj]
                    sz += np.cos(s)
                    n += 1
            if n > 0 and n / len(offs) >= min_frac:
                out[i, j] = min(max(1.0 - np.sqrt(sx * sx + sy * sy + sz * sz) / n, 0.0), 1.0)
    return out


def _brute_bpi(z, valid, r_in, r_out, min_frac):
    h, w = z.shape
    out = np.full((h, w), np.nan)
    offs = [
        (dy, dx)
        for dy in range(-r_out, r_out + 1)
        for dx in range(-r_out, r_out + 1)
        if r_in * r_in < dy * dy + dx * dx <= r_out * r_out
    ]
    v = valid & np.isfinite(z)
    for i in range(h):
        for j in range(w):
            if not v[i, j]:
                continue
            vals = [
                z[i + dy, j + dx]
                for dy, dx in offs
                if 0 <= i + dy < h and 0 <= j + dx < w and v[i + dy, j + dx]
            ]
            if vals and len(vals) / len(offs) >= min_frac:
                out[i, j] = z[i, j] - float(np.mean(vals))
    return out


@pytest.mark.parametrize("radius", [1, 3])
def test_vrm_matches_brute_force(radius: int) -> None:
    rng = np.random.default_rng(radius)
    z, valid = _random_surface(rng)
    _, a_sin, a_cos, s_rad = compute_horn_slope_aspect(z, valid, cell_m=5.0)
    got = compute_vrm(s_rad, a_sin, a_cos, valid, radius)
    ref = _brute_vrm(s_rad, a_sin, a_cos, valid, radius, 0.5)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    m = ~np.isnan(ref)
    assert m.sum() > 100
    np.testing.assert_allclose(got[m], ref[m], atol=1e-9)


@pytest.mark.parametrize(("r_in", "r_out"), [(0, 3), (2, 6)])
def test_bpi_matches_brute_force(r_in: int, r_out: int) -> None:
    rng = np.random.default_rng(10 + r_out)
    z, valid = _random_surface(rng)
    got = compute_bpi(z, valid, r_in, r_out)
    ref = _brute_bpi(z, valid, r_in, r_out, 0.5)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    m = ~np.isnan(ref)
    assert m.sum() > 100
    np.testing.assert_allclose(got[m], ref[m], atol=1e-8)


# --------------------------------------------------------------------------- #
# Closed-form checks on planes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(("a", "b"), [(0.1, 0.0), (0.0, -0.2), (0.3, 0.4), (-0.05, 0.12)])
def test_horn_slope_aspect_on_plane(a: float, b: float) -> None:
    """z = a*East + b*North on a north-up grid (row index increases southward)."""
    cell = 5.0
    h, w = 20, 24
    rows, cols = np.mgrid[0:h, 0:w]
    east, north = cols * cell, -rows * cell
    z = a * east + b * north
    valid = np.ones((h, w), dtype=bool)
    _, a_sin, a_cos, s_rad = compute_horn_slope_aspect(z, valid, cell_m=cell)
    inner = (slice(1, -1), slice(1, -1))
    np.testing.assert_allclose(s_rad[inner], np.arctan(np.hypot(a, b)), atol=1e-12)
    g = np.hypot(a, b)
    np.testing.assert_allclose(a_sin[inner], -a / g, atol=1e-12)  # downslope East component
    np.testing.assert_allclose(a_cos[inner], -b / g, atol=1e-12)  # downslope North component


def test_vrm_and_bpi_are_zero_on_a_plane() -> None:
    rows, cols = np.mgrid[0:40, 0:40]
    z = -30.0 + 0.4 * cols - 0.25 * rows
    valid = np.ones_like(z, dtype=bool)
    _, a_sin, a_cos, s_rad = compute_horn_slope_aspect(z, valid, cell_m=5.0)
    vrm = compute_vrm(s_rad, a_sin, a_cos, valid, 3)
    bpi = compute_bpi(z, valid, 2, 6)
    core = (slice(8, -8), slice(8, -8))
    np.testing.assert_allclose(vrm[core], 0.0, atol=1e-9)
    np.testing.assert_allclose(bpi[core], 0.0, atol=1e-8)
