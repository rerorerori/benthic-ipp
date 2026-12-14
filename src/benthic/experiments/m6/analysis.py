"""Statistical analysis, descriptive summaries, and NLL-distance figure for M6 rollout.

Implements pre-registered Spec 06 §6:
    - Family R (primary, 6 tests, Holm): {rollout_hybrid - thesis_hybrid,
      rollout_hybrid - lawnmower} x {4000, 5500, 8000} m.
    - Family R' (exploratory, 6 tests, separate Holm): {rollout_hybrid - rollout_hybrid_d1,
      rollout_hybrid_d1 - thesis_hybrid} x {4000, 5500, 8000} m.
    - Exact two-sided Wilcoxon signed-rank (zero_method='zsplit'), n=20 windows pooled,
      median difference, 10,000-resample window-level bootstrap 95% CI of the median
      (seed=42), practical equivalence band ±0.01 nat.
    - Descriptive tables: _lab - rollout_hybrid, acc/ece/t_plan_mean_s, and unified
      spread/revisit metrics across M6, M5, and M5c.
    - Figure: window-median NLL vs distance curves by strategy.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from benthic.analysis.spread import compute_spread_table  # noqa: E402
from benthic.common.seed import make_rng  # noqa: E402

DIST_MATCH_TOL_M: float = 5.0


def _holm_adjust(p_raw: np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni p-value adjustment."""
    m = len(p_raw)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(p_raw)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(p_raw[idx]) * float(m - rank)
        running_max = max(running_max, min(1.0, val))
        adjusted[idx] = running_max
    return adjusted


def _paired_wilcoxon_median(
    diffs: np.ndarray,
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    equiv_margin: float = 0.01,
) -> dict[str, float | int | bool]:
    """Exact two-sided Wilcoxon (zsplit) + bootstrap 95% CI of the median."""
    d = np.asarray(diffs, dtype=np.float64)
    n = d.size
    med = float(np.median(d))
    mean = float(np.mean(d))
    n_neg = int(np.sum(d < 0.0))

    if np.all(d == 0.0):
        p_raw = 1.0
    else:
        res = wilcoxon(d, zero_method="zsplit", alternative="two-sided", method="exact")
        p_raw = float(res.pvalue)

    rng = make_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_medians = np.median(d[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_medians, [2.5, 97.5])
    equiv = bool(ci_lo > -equiv_margin and ci_hi < equiv_margin)

    return {
        "n_windows": int(n),
        "median_diff": med,
        "mean_diff": mean,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "n_neg": n_neg,
        "p_raw": p_raw,
        "practical_equiv": equiv,
    }


def _row_at_budget(cdf: pd.DataFrame, budget_m: float) -> pd.Series:
    """Return the curve.csv row closest to ``budget_m`` (must be within ``DIST_MATCH_TOL_M``)."""
    dists = cdf["dist_m"].to_numpy(dtype=np.float64)
    idx = int(np.argmin(np.abs(dists - float(budget_m))))
    if abs(float(dists[idx]) - float(budget_m)) > DIST_MATCH_TOL_M:
        raise ValueError(
            f"No curve.csv row within {DIST_MATCH_TOL_M} m of {budget_m} m "
            f"(closest={dists[idx]:.2f} m)."
        )
    return cdf.iloc[idx]


def collect_m6_summary(
    cfg: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    m6_strategies: Sequence[str],
) -> pd.DataFrame:
    """Load budget-level metrics for M6 strategies and M5 baselines (thesis, lawnmower)."""
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    b_max = max(budgets)
    seeds = [int(s) for s in cfg["seeds"]]
    m6_runs = Path(cfg["output_dir"]) / "runs"
    m5_runs = Path(cfg["m5_results_dir"]) / "runs"

    rows: list[dict[str, Any]] = []

    for wrow in eval_wins.itertuples(index=False):
        blk = str(wrow.block)
        wid = str(wrow.window_id)
        for s in seeds:
            # M6 strategies (single B=8000 run, read at 4000/5500/8000)
            for strat in m6_strategies:
                cp = m6_runs / "gp" / blk / wid / strat / f"b{b_max}" / f"s{s}" / "curve.csv"
                if not cp.exists():
                    continue
                cdf = pd.read_csv(cp)
                for b_int in budgets:
                    r = _row_at_budget(cdf, float(b_int))
                    rows.append(
                        {
                            "source": "M6",
                            "strategy": strat,
                            "block": blk,
                            "window_id": wid,
                            "seed": s,
                            "budget_m": b_int,
                            "nll": float(r["nll"]),
                            "acc": float(r["acc"]),
                            "ece": float(r["ece"]),
                            "brier": float(r["brier"]),
                            "macro_f1": float(r["macro_f1"]),
                            "t_plan_mean_s": float(r.get("t_plan_mean_s", float("nan"))),
                        }
                    )

            # M5 thesis_hybrid (single B=8000 run)
            th_cp = m5_runs / "gp" / blk / wid / f"thesis_hybrid_seed{s}" / "curve.csv"
            if th_cp.exists():
                cdf = pd.read_csv(th_cp)
                for b_int in budgets:
                    r = _row_at_budget(cdf, float(b_int))
                    rows.append(
                        {
                            "source": "M5",
                            "strategy": "thesis_hybrid",
                            "block": blk,
                            "window_id": wid,
                            "seed": s,
                            "budget_m": b_int,
                            "nll": float(r["nll"]),
                            "acc": float(r["acc"]),
                            "ece": float(r["ece"]),
                            "brier": float(r["brier"]),
                            "macro_f1": float(r["macro_f1"]),
                            "t_plan_mean_s": float("nan"),
                        }
                    )

            # M5 lawnmower (separate B=4000, 5500, 8000 runs)
            for b_int in budgets:
                lm_cp = m5_runs / "gp" / blk / wid / f"lawnmower_B{b_int}_seed{s}" / "curve.csv"
                if lm_cp.exists():
                    cdf = pd.read_csv(lm_cp)
                    r = _row_at_budget(cdf, float(b_int))
                    rows.append(
                        {
                            "source": "M5",
                            "strategy": "lawnmower",
                            "block": blk,
                            "window_id": wid,
                            "seed": s,
                            "budget_m": b_int,
                            "nll": float(r["nll"]),
                            "acc": float(r["acc"]),
                            "ece": float(r["ece"]),
                            "brier": float(r["brier"]),
                            "macro_f1": float(r["macro_f1"]),
                            "t_plan_mean_s": float("nan"),
                        }
                    )

    return pd.DataFrame(rows)


def compute_family_tests(
    summary_df: pd.DataFrame,
    contrasts: Sequence[tuple[str, str]],
    budgets: Sequence[int],
    *,
    family_name: str,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    equiv_margin: float = 0.01,
) -> pd.DataFrame:
    """Run paired window-level Wilcoxon + Holm + median bootstrap CI for a test family."""
    win_df = summary_df.groupby(["strategy", "block", "window_id", "budget_m"], as_index=False)[
        "nll"
    ].mean()

    rows: list[dict[str, Any]] = []
    for strat_a, strat_b in contrasts:
        for b_int in budgets:
            sub_a = win_df[(win_df["strategy"] == strat_a) & (win_df["budget_m"] == b_int)]
            sub_b = win_df[(win_df["strategy"] == strat_b) & (win_df["budget_m"] == b_int)]
            merged = sub_a.merge(
                sub_b, on=["block", "window_id", "budget_m"], suffixes=("_a", "_b")
            ).sort_values("window_id")
            if merged.empty:
                continue
            diffs = (merged["nll_a"] - merged["nll_b"]).to_numpy(dtype=np.float64)
            stats = _paired_wilcoxon_median(
                diffs, n_bootstrap=n_bootstrap, seed=seed, equiv_margin=equiv_margin
            )
            hmb_mask = merged["block"] == "offshore_half_moon_bay"
            bod_mask = merged["block"] == "offshore_bodega_head"
            med_hmb = float(np.median(diffs[hmb_mask])) if np.any(hmb_mask) else float("nan")
            med_bod = float(np.median(diffs[bod_mask])) if np.any(bod_mask) else float("nan")
            rows.append(
                {
                    "family": family_name,
                    "contrast": f"{strat_a} - {strat_b}",
                    "strategy_a": strat_a,
                    "strategy_b": strat_b,
                    "budget_m": int(b_int),
                    **stats,
                    "median_hmb": med_hmb,
                    "median_bodega": med_bod,
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = _holm_adjust(df["p_raw"].to_numpy(dtype=np.float64))
    return df


def plot_m6_nll_curves(
    cfg: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    m6_strategies: Sequence[str],
    out_path: Path,
) -> None:
    """Plot window-median NLL vs distance curves across M6 and M5 reference strategies."""
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    b_max = max(budgets)
    seeds = [int(s) for s in cfg["seeds"]]
    m6_runs = Path(cfg["output_dir"]) / "runs"
    m5_runs = Path(cfg["m5_results_dir"]) / "runs"

    curve_rows: list[dict[str, Any]] = []
    for wrow in eval_wins.itertuples(index=False):
        blk = str(wrow.block)
        wid = str(wrow.window_id)
        for s in seeds:
            for strat in m6_strategies:
                cp = m6_runs / "gp" / blk / wid / strat / f"b{b_max}" / f"s{s}" / "curve.csv"
                if cp.exists():
                    cdf = pd.read_csv(cp)
                    for r in cdf.itertuples(index=False):
                        curve_rows.append(
                            {
                                "strategy": strat,
                                "window_id": wid,
                                "seed": s,
                                "dist_m": round(float(r.dist_m)),
                                "nll": float(r.nll),
                            }
                        )
            th_cp = m5_runs / "gp" / blk / wid / f"thesis_hybrid_seed{s}" / "curve.csv"
            if th_cp.exists():
                cdf = pd.read_csv(th_cp)
                for r in cdf.itertuples(index=False):
                    curve_rows.append(
                        {
                            "strategy": "thesis_hybrid",
                            "window_id": wid,
                            "seed": s,
                            "dist_m": round(float(r.dist_m)),
                            "nll": float(r.nll),
                        }
                    )
            lm_cp = m5_runs / "gp" / blk / wid / f"lawnmower_B{b_max}_seed{s}" / "curve.csv"
            if lm_cp.exists():
                cdf = pd.read_csv(lm_cp)
                for r in cdf.itertuples(index=False):
                    curve_rows.append(
                        {
                            "strategy": "lawnmower_B8000",
                            "window_id": wid,
                            "seed": s,
                            "dist_m": round(float(r.dist_m)),
                            "nll": float(r.nll),
                        }
                    )
            for b_int in budgets:
                lm_b = m5_runs / "gp" / blk / wid / f"lawnmower_B{b_int}_seed{s}" / "curve.csv"
                if lm_b.exists():
                    cdf = pd.read_csv(lm_b)
                    r = _row_at_budget(cdf, float(b_int))
                    curve_rows.append(
                        {
                            "strategy": "lawnmower_matched",
                            "window_id": wid,
                            "seed": s,
                            "dist_m": b_int,
                            "nll": float(r["nll"]),
                        }
                    )

    df = pd.DataFrame(curve_rows)
    win_df = df.groupby(["strategy", "window_id", "dist_m"], as_index=False)["nll"].mean()
    med_df = win_df.groupby(["strategy", "dist_m"], as_index=False)["nll"].agg(
        median="median",
        q25=lambda x: float(np.percentile(x, 25)),
        q75=lambda x: float(np.percentile(x, 75)),
    )

    styles: dict[str, dict[str, Any]] = {
        "rollout_hybrid": {
            "label": "rollout_hybrid (D=3, G=12)",
            "color": "#1f77b4",
            "lw": 2.2,
            "ls": "-",
        },
        "rollout_hybrid_d1": {
            "label": "rollout_hybrid_d1 (D=1, G=12)",
            "color": "#2ca02c",
            "lw": 1.8,
            "ls": "--",
        },
        "rollout_hybrid_lab": {
            "label": "rollout_hybrid_lab (D=3, L=4)",
            "color": "#9467bd",
            "lw": 1.8,
            "ls": "-.",
        },
        "thesis_hybrid": {
            "label": "thesis_hybrid (M5)",
            "color": "#ff7f0e",
            "lw": 2.0,
            "ls": ":",
        },
        "lawnmower_B8000": {
            "label": "lawnmower B=8000 (M5)",
            "color": "#555555",
            "lw": 1.5,
            "ls": "-",
            "alpha": 0.7,
        },
    }

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    for strat, st in styles.items():
        sub = med_df[med_df["strategy"] == strat].sort_values("dist_m")
        if sub.empty:
            continue
        ax.plot(
            sub["dist_m"],
            sub["median"],
            label=st["label"],
            color=st["color"],
            linewidth=st["lw"],
            linestyle=st["ls"],
            alpha=st.get("alpha", 1.0),
        )
        if strat == "rollout_hybrid":
            ax.fill_between(sub["dist_m"], sub["q25"], sub["q75"], color=st["color"], alpha=0.12)

    lm_pts = med_df[med_df["strategy"] == "lawnmower_matched"].sort_values("dist_m")
    if not lm_pts.empty:
        ax.scatter(
            lm_pts["dist_m"],
            lm_pts["median"],
            color="#111111",
            marker="D",
            s=42,
            zorder=5,
            label="lawnmower (budget-matched)",
        )

    for b_int in budgets:
        ax.axvline(b_int, color="#cccccc", linestyle="--", linewidth=0.9, zorder=0)

    ax.set_xlabel("Distance traveled (m)")
    ax.set_ylabel("Window-median NLL (nats, n=20 windows)")
    ax.set_title("M6 Non-Myopic Rollout vs M5 Baselines (GP, H features)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_m6_analysis(
    cfg: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    m6_strategies: Sequence[str],
) -> dict[str, Path]:
    """Run full M6 statistical analysis, spread computation, and figure generation."""
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(cfg["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    stats_cfg = cfg.get("stats", {})
    n_boot = int(stats_cfg.get("n_bootstrap", 10_000))
    boot_seed = int(stats_cfg.get("seed", 42))
    equiv_margin = float(stats_cfg.get("equivalence_margin_nat", 0.01))

    summary_df = collect_m6_summary(cfg, windows_df, m6_strategies=m6_strategies)
    summary_path = out_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)

    fam_r = compute_family_tests(
        summary_df,
        contrasts=[
            ("rollout_hybrid", "thesis_hybrid"),
            ("rollout_hybrid", "lawnmower"),
        ],
        budgets=budgets,
        family_name="familyR_primary",
        n_bootstrap=n_boot,
        seed=boot_seed,
        equiv_margin=equiv_margin,
    )
    fam_r_path = out_dir / "stats_familyR.csv"
    fam_r.to_csv(fam_r_path, index=False)

    fam_rp = compute_family_tests(
        summary_df,
        contrasts=[
            ("rollout_hybrid", "rollout_hybrid_d1"),
            ("rollout_hybrid_d1", "thesis_hybrid"),
        ],
        budgets=budgets,
        family_name="familyR_prime_exploratory",
        n_bootstrap=n_boot,
        seed=boot_seed,
        equiv_margin=equiv_margin,
    )
    fam_rp_path = out_dir / "stats_familyR_prime.csv"
    fam_rp.to_csv(fam_rp_path, index=False)

    # Descriptive _lab - rollout_hybrid (no hypothesis test per Spec §6)
    desc_rows: list[dict[str, Any]] = []
    if "rollout_hybrid_lab" in m6_strategies:
        win_df = summary_df.groupby(["strategy", "block", "window_id", "budget_m"], as_index=False)[
            "nll"
        ].mean()
        for b_int in budgets:
            sub_a = win_df[
                (win_df["strategy"] == "rollout_hybrid_lab") & (win_df["budget_m"] == b_int)
            ]
            sub_b = win_df[(win_df["strategy"] == "rollout_hybrid") & (win_df["budget_m"] == b_int)]
            m = sub_a.merge(
                sub_b, on=["block", "window_id", "budget_m"], suffixes=("_a", "_b")
            ).sort_values("window_id")
            if not m.empty:
                d = (m["nll_a"] - m["nll_b"]).to_numpy(dtype=np.float64)
                st = _paired_wilcoxon_median(
                    d, n_bootstrap=n_boot, seed=boot_seed, equiv_margin=equiv_margin
                )
                desc_rows.append(
                    {
                        "contrast": "rollout_hybrid_lab - rollout_hybrid",
                        "budget_m": b_int,
                        "n_windows": st["n_windows"],
                        "median_diff": st["median_diff"],
                        "mean_diff": st["mean_diff"],
                        "ci95_lo": st["ci95_lo"],
                        "ci95_hi": st["ci95_hi"],
                        "n_neg": st["n_neg"],
                    }
                )
    lab_desc_path = out_dir / "descriptive_lab_vs_rollout.csv"
    pd.DataFrame(desc_rows).to_csv(lab_desc_path, index=False)

    # Unified spread & revisit table across M6, M5, and M5c
    m5c_runs = Path(cfg["m5c_results_dir"]) / "runs" if "m5c_results_dir" in cfg else None
    spread_df = compute_spread_table(
        windows_df,
        budgets_m=budgets,
        seeds=cfg["seeds"],
        m6_runs_dir=out_dir / "runs",
        m6_strategies=m6_strategies,
        m5_runs_dir=Path(cfg["m5_results_dir"]) / "runs",
        m5c_runs_dir=m5c_runs,
        obs_radius_m=float(cfg["mission"]["obs_radius_m"]),
        goal_block_m=float(cfg["mission"]["goal_block_m"]),
    )
    spread_path = out_dir / "spread_metrics.csv"
    spread_df.to_csv(spread_path, index=False)

    fig_path = fig_dir / "m6_nll_curves.png"
    plot_m6_nll_curves(cfg, windows_df, m6_strategies=m6_strategies, out_path=fig_path)

    return {
        "summary": summary_path,
        "familyR": fam_r_path,
        "familyR_prime": fam_rp_path,
        "lab_desc": lab_desc_path,
        "spread": spread_path,
        "figure": fig_path,
    }
