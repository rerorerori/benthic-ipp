"""Unit tests for M2b evaluation utilities (Holm-Bonferroni, Wilcoxon, video metrics)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from benthic.features.ssl.evaluate import (
    compute_video_metrics,
    compute_wilcoxon_holm_stats,
    holm_bonferroni,
)


def test_holm_bonferroni_analytical() -> None:
    """Verify Holm-Bonferroni step-down adjustment against hand-calculated values."""
    # p_raw = [0.01, 0.04, 0.03, 0.005] -> sorted: 0.005 (x4=0.02), 0.01 (x3=0.03),
    # 0.03 (x2=0.06), 0.04 (x1=0.04 -> monotone max with 0.06 -> 0.06)
    p_raw = np.array([0.01, 0.04, 0.03, 0.005], dtype=np.float64)
    expected = np.array([0.03, 0.06, 0.06, 0.02], dtype=np.float64)
    got = holm_bonferroni(p_raw)
    np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0.0)


def test_holm_bonferroni_preserves_nan_and_caps_at_one() -> None:
    """NaNs are preserved and adjusted p-values never exceed 1.0."""
    p_raw = np.array([0.4, np.nan, 0.6], dtype=np.float64)
    got = holm_bonferroni(p_raw)
    assert got[0] == pytest.approx(0.8, abs=1e-12)
    assert np.isnan(got[1])
    assert got[2] == pytest.approx(0.8, abs=1e-12)


def test_video_metrics_analytical() -> None:
    """Verify 3-class and rock-vs-non-rock accuracy on a 4-sample hand example."""
    # Preds: [0, 1, 2, 2], True: [0, 0, 2, 1]
    # 3-class matches: idx 0, 2 -> 2/4 = 0.50
    # Rock (class 2) binary: pred=[F, F, T, T], true=[F, F, T, F] -> 3/4 = 0.75
    probs = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.1, 0.8],
            [0.1, 0.2, 0.7],
        ],
        dtype=np.float64,
    )
    y_vid = np.array([0, 0, 2, 1], dtype=np.int64)
    m = compute_video_metrics(probs, y_vid)
    assert m["video_acc_3class"] == pytest.approx(0.50, abs=1e-12)
    assert m["video_acc_rock"] == pytest.approx(0.75, abs=1e-12)


def test_wilcoxon_all_zero_diff_untestable() -> None:
    """All-zero paired differences produce NaN p_raw/p_holm rather than crashing."""
    rows = []
    for s in range(10):
        for fs in ("H", "Z"):
            rows.append(
                {
                    "feature_set": fs,
                    "model": "logistic",
                    "n": "50",
                    "seed": s,
                    "region": "hmb_test",
                    "metric": "nll",
                    "value": 0.5,
                    "C_or_wd": 1.0,
                }
            )
    df = pd.DataFrame(rows)
    stats = compute_wilcoxon_holm_stats(df)
    assert len(stats) == 1
    assert stats.iloc[0]["mean_diff"] == 0.0
    assert np.isnan(stats.iloc[0]["p_raw"])
    assert np.isnan(stats.iloc[0]["p_holm"])
