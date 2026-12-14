"""Statistical analysis, descriptive summaries, and NLL-distance figure for M7.

Implements pre-registered Spec 07 §6 & SAPMA-1:
    - Family F (primary, 6 tests, Holm): fcover_hybrid - {lawnmower, thesis_hybrid}
      x {4000, 5500, 8000} m.
    - Family F' (exploratory, 5 tests, separate Holm, SAPMA-1):
      fcover_ent_hybrid - fcover_hybrid x {4000, 5500, 8000} m,
      cover_then_adapt - lawnmower at B = 8000 m,
      cover_then_adapt - thesis_hybrid at B = 8000 m.
    - Exact two-sided Wilcoxon (zsplit), n=20 windows pooled, median diff,
      10,000-resample bootstrap 95% CI of the median (seed 42), ±0.01 nat equivalence.
    - Descriptive: per-region medians, acc, ece, cluster coverage (n_clusters_obs, pi_cover),
      spread/revisit metrics (spread.py), and cover_then_adapt at 4000/5500 m.
    - Figure: window-median NLL vs distance curves across M7 + M5 baselines.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from benthic.analysis.spread import compute_spread_table  # noqa: E402
from benthic.experiments.m6.analysis import (  # noqa: E402
    _holm_adjust,
    _paired_wilcoxon_median,
    _row_at_budget,
)


def collect_m7_summary(
    cfg: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    m7_strategies: Sequence[str],
) -> pd.DataFrame:
    """Load budget-level metrics for M7 strategies and M5 baselines (thesis, lawnmower)."""
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    b_max = max(budgets)
    seeds = [int(s) for s in cfg["seeds"]]
    m7_runs = Path(cfg["output_dir"]) / "runs"
    m5_runs = Path(cfg["m5_results_dir"]) / "runs"

    rows: list[dict[str, Any]] = []
    for wrow in eval_wins.itertuples(index=False):
        blk = str(wrow.block)
        wid = str(wrow.window_id)
        for s in seeds:
            for strat in m7_strategies:
                cp = m7_runs / "gp" / blk / wid / strat / f"b{b_max}" / f"s{s}" / "curve.csv"
                if not cp.exists():
                    continue
                cdf = pd.read_csv(cp)
                for b_int in budgets:
                    r = _row_at_budget(cdf, float(b_int))
                    rows.append(
                        {
                            "source": "M7",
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
                            "n_clusters_obs": float(r.get("n_clusters_obs", float("nan"))),
                            "pi_cover": float(r.get("pi_cover", float("nan"))),
                        }
                    )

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
                            "n_clusters_obs": float("nan"),
                            "pi_cover": float("nan"),
                        }
                    )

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
                            "n_clusters_obs": float("nan"),
                            "pi_cover": float("nan"),
                        }
                    )

    return pd.DataFrame(rows)


def compute_m7_contrast_family(
    summary_df: pd.DataFrame,
    spec_list: Sequence[tuple[str, str, int]],
    *,
    family_name: str,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    equiv_margin: float = 0.01,
) -> pd.DataFrame:
    """Run paired window-level Wilcoxon + Holm + median bootstrap CI for ``(a, b, budget_m)``."""
    win_df = summary_df.groupby(["strategy", "block", "window_id", "budget_m"], as_index=False)[
        "nll"
    ].mean()

    rows: list[dict[str, Any]] = []
    for strat_a, strat_b, b_int in spec_list:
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


def plot_m7_nll_curves(
    cfg: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    m7_strategies: Sequence[str],
    out_path: Path,
) -> None:
    """Plot window-median NLL vs distance curves across M7 strategies and M5 baselines."""
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    b_max = max(budgets)
    seeds = [int(s) for s in cfg["seeds"]]
    m7_runs = Path(cfg["output_dir"]) / "runs"
    m5_runs = Path(cfg["m5_results_dir"]) / "runs"

    curve_rows: list[dict[str, Any]] = []
    for wrow in eval_wins.itertuples(index=False):
        blk = str(wrow.block)
        wid = str(wrow.window_id)
        for s in seeds:
            for strat in m7_strategies:
                cp = m7_runs / "gp" / blk / wid / strat / f"b{b_max}" / f"s{s}" / "curve.csv"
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
        "fcover_hybrid": {
            "label": "fcover_hybrid (K=32, m=10)",
            "color": "#1f77b4",
            "lw": 2.2,
            "ls": "-",
        },
        "fcover_ent_hybrid": {
            "label": "fcover_ent_hybrid",
            "color": "#2ca02c",
            "lw": 1.9,
            "ls": "--",
        },
        "cover_then_adapt": {
            "label": "cover_then_adapt (B=8000, rho=0.5)",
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
        if strat == "fcover_hybrid":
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
    ax.set_title("M7 Feature-Space Coverage vs M5 Baselines (GP, H features)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_m7_analysis(
    cfg: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    m7_strategies: Sequence[str],
) -> dict[str, Path]:
    """Run full M7 statistical analysis (Aile F & F'), spread metrics, and figure."""
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(cfg["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    b_max = max(budgets)
    stats_cfg = cfg.get("stats", {})
    n_boot = int(stats_cfg.get("n_bootstrap", 10_000))
    boot_seed = int(stats_cfg.get("seed", 42))
    equiv_margin = float(stats_cfg.get("equivalence_margin_nat", 0.01))

    summary_df = collect_m7_summary(cfg, windows_df, m7_strategies=m7_strategies)
    summary_path = out_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)

    # Aile F (primary, 6 tests, Holm)
    fam_f_specs = [("fcover_hybrid", "lawnmower", b) for b in budgets] + [
        ("fcover_hybrid", "thesis_hybrid", b) for b in budgets
    ]
    fam_f = compute_m7_contrast_family(
        summary_df,
        fam_f_specs,
        family_name="familyF_primary",
        n_bootstrap=n_boot,
        seed=boot_seed,
        equiv_margin=equiv_margin,
    )
    fam_f_path = out_dir / "stats_familyF.csv"
    fam_f.to_csv(fam_f_path, index=False)

    # Aile F' (exploratory, 5 tests, separate Holm, SAPMA-1)
    fam_fp_specs = [("fcover_ent_hybrid", "fcover_hybrid", b) for b in budgets] + [
        ("cover_then_adapt", "lawnmower", b_max),
        ("cover_then_adapt", "thesis_hybrid", b_max),
    ]
    fam_fp = compute_m7_contrast_family(
        summary_df,
        fam_fp_specs,
        family_name="familyF_prime_exploratory",
        n_bootstrap=n_boot,
        seed=boot_seed,
        equiv_margin=equiv_margin,
    )
    fam_fp_path = out_dir / "stats_familyF_prime.csv"
    fam_fp.to_csv(fam_fp_path, index=False)

    # Spread & revisit metrics (M7 + M5 baselines)
    spread_df = compute_spread_table(
        windows_df,
        budgets_m=budgets,
        seeds=cfg["seeds"],
        m6_runs_dir=out_dir / "runs",
        m6_strategies=m7_strategies,
        m5_runs_dir=Path(cfg["m5_results_dir"]) / "runs",
        m5_strategies=("thesis_hybrid", "lawnmower"),
        m5c_runs_dir=None,
        obs_radius_m=float(cfg["mission"]["obs_radius_m"]),
        goal_block_m=float(cfg["mission"]["goal_block_m"]),
    )
    if not spread_df.empty:
        spread_df.loc[spread_df["source"] == "M6", "source"] = "M7"
    spread_path = out_dir / "spread_metrics.csv"
    spread_df.to_csv(spread_path, index=False)

    fig_path = fig_dir / "m7_nll_curves.png"
    plot_m7_nll_curves(cfg, windows_df, m7_strategies=m7_strategies, out_path=fig_path)

    return {
        "summary": summary_path,
        "familyF": fam_f_path,
        "familyF_prime": fam_fp_path,
        "spread": spread_path,
        "figure": fig_path,
    }
