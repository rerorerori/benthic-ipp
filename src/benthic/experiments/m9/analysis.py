"""Statistical analysis, descriptive summaries, and NLL-distance figure for M9.

Implements pre-registered Spec 09 §6:
    - Family N (primary, 12 tests, Holm): [strat]_kappa - [strat]_0 for
      strat in {lawnmower, thesis_hybrid}, kappa in {0.001, 0.005}, B in {4000, 5500, 8000}.
    - Family N' (exploratory, 6 tests, separate Holm):
      [thesis_hybrid - lawnmower]_kappa - [thesis_hybrid - lawnmower]_0, kappa x B.
    - Exact two-sided Wilcoxon (zsplit), n=20 windows pooled, median diff,
      10,000-resample bootstrap 95% CI of the median (seed 42), ±0.01 nat equivalence.
    - Descriptive: per-region medians, acc, ece, |e| distribution, observation loss rate,
      and mislabeling fraction.
    - Figure: window-median NLL vs distance for kappa in {0, 0.001, 0.005}
      (lawnmower & thesis_hybrid).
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

from benthic.experiments.m6.analysis import (  # noqa: E402
    _holm_adjust,
    _paired_wilcoxon_median,
    _row_at_budget,
)
from benthic.experiments.m9.runner import kappa_tag  # noqa: E402


def collect_m9_summary(cfg: dict[str, Any], windows_df: pd.DataFrame) -> pd.DataFrame:
    """Load budget-level metrics for kappa=0 (M5) and kappa in {0.001, 0.005} (M9)."""
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    b_max = max(budgets)
    seeds = [int(s) for s in cfg["seeds"]]
    kappas = [float(k) for k in cfg["drift"]["kappas"]]
    m9_runs = Path(cfg["output_dir"]) / "runs"
    m5_runs = Path(cfg["m5_results_dir"]) / "runs"

    rows: list[dict[str, Any]] = []
    for wrow in eval_wins.itertuples(index=False):
        blk = str(wrow.block)
        wid = str(wrow.window_id)
        for s in seeds:
            # kappa = 0 from M5
            th_m5 = m5_runs / "gp" / blk / wid / f"thesis_hybrid_seed{s}" / "curve.csv"
            if th_m5.exists():
                cdf = pd.read_csv(th_m5)
                for b_int in budgets:
                    r = _row_at_budget(cdf, float(b_int))
                    rows.append(
                        {
                            "kappa": 0.0,
                            "strategy": "thesis_hybrid",
                            "block": blk,
                            "window_id": wid,
                            "seed": s,
                            "budget_m": b_int,
                            "nll": float(r["nll"]),
                            "acc": float(r["acc"]),
                            "ece": float(r["ece"]),
                            "drift_m": 0.0,
                            "n_lost_true": 0,
                            "n_lost_est": 0,
                            "n_obs_events": int(r["n_obs"]),
                            "loss_rate": 0.0,
                            "frac_mislabeled": 0.0,
                        }
                    )
            for b_int in budgets:
                lm_m5 = m5_runs / "gp" / blk / wid / f"lawnmower_B{b_int}_seed{s}" / "curve.csv"
                if lm_m5.exists():
                    cdf = pd.read_csv(lm_m5)
                    r = _row_at_budget(cdf, float(b_int))
                    rows.append(
                        {
                            "kappa": 0.0,
                            "strategy": "lawnmower",
                            "block": blk,
                            "window_id": wid,
                            "seed": s,
                            "budget_m": b_int,
                            "nll": float(r["nll"]),
                            "acc": float(r["acc"]),
                            "ece": float(r["ece"]),
                            "drift_m": 0.0,
                            "n_lost_true": 0,
                            "n_lost_est": 0,
                            "n_obs_events": int(r["n_obs"]),
                            "loss_rate": 0.0,
                            "frac_mislabeled": 0.0,
                        }
                    )

            # kappa > 0 from M9
            for k_val in kappas:
                ktag = kappa_tag(k_val)
                th_p = (
                    m9_runs
                    / "gp"
                    / ktag
                    / blk
                    / wid
                    / "thesis_hybrid"
                    / f"b{b_max}"
                    / f"s{s}"
                    / "curve.csv"
                )
                if th_p.exists():
                    cdf = pd.read_csv(th_p)
                    for b_int in budgets:
                        r = _row_at_budget(cdf, float(b_int))
                        n_lt = int(r["n_lost_true"])
                        n_le = int(r["n_lost_est"])
                        n_ev = int(r.get("n_obs_events", 0))
                        att = n_lt + n_le + n_ev
                        rows.append(
                            {
                                "kappa": k_val,
                                "strategy": "thesis_hybrid",
                                "block": blk,
                                "window_id": wid,
                                "seed": s,
                                "budget_m": b_int,
                                "nll": float(r["nll"]),
                                "acc": float(r["acc"]),
                                "ece": float(r["ece"]),
                                "drift_m": float(r["drift_m"]),
                                "n_lost_true": n_lt,
                                "n_lost_est": n_le,
                                "n_obs_events": n_ev,
                                "loss_rate": float(n_lt + n_le) / float(att) if att > 0 else 0.0,
                                "frac_mislabeled": float(r["frac_mislabeled"]),
                            }
                        )
                for b_int in budgets:
                    lm_p = (
                        m9_runs
                        / "gp"
                        / ktag
                        / blk
                        / wid
                        / "lawnmower"
                        / f"b{b_int}"
                        / f"s{s}"
                        / "curve.csv"
                    )
                    if lm_p.exists():
                        cdf = pd.read_csv(lm_p)
                        r = _row_at_budget(cdf, float(b_int))
                        n_lt = int(r["n_lost_true"])
                        n_le = int(r["n_lost_est"])
                        n_ev = int(r.get("n_obs_events", 0))
                        att = n_lt + n_le + n_ev
                        rows.append(
                            {
                                "kappa": k_val,
                                "strategy": "lawnmower",
                                "block": blk,
                                "window_id": wid,
                                "seed": s,
                                "budget_m": b_int,
                                "nll": float(r["nll"]),
                                "acc": float(r["acc"]),
                                "ece": float(r["ece"]),
                                "drift_m": float(r["drift_m"]),
                                "n_lost_true": n_lt,
                                "n_lost_est": n_le,
                                "n_obs_events": n_ev,
                                "loss_rate": float(n_lt + n_le) / float(att) if att > 0 else 0.0,
                                "frac_mislabeled": float(r["frac_mislabeled"]),
                            }
                        )

    return pd.DataFrame(rows)


def compute_family_N(
    summary_df: pd.DataFrame,
    kappas: Sequence[float],
    budgets: Sequence[int],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    equiv_margin: float = 0.01,
) -> pd.DataFrame:
    """Family N (primary, 12 tests, Holm): [strat]_kappa - [strat]_0."""
    win_df = summary_df.groupby(
        ["kappa", "strategy", "block", "window_id", "budget_m"], as_index=False
    )["nll"].mean()

    rows: list[dict[str, Any]] = []
    for strat in ("lawnmower", "thesis_hybrid"):
        for k_val in kappas:
            for b_int in budgets:
                sa = win_df[
                    (win_df["kappa"] == k_val)
                    & (win_df["strategy"] == strat)
                    & (win_df["budget_m"] == b_int)
                ]
                sb = win_df[
                    (win_df["kappa"] == 0.0)
                    & (win_df["strategy"] == strat)
                    & (win_df["budget_m"] == b_int)
                ]
                m = sa.merge(
                    sb, on=["block", "window_id", "budget_m"], suffixes=("_a", "_b")
                ).sort_values("window_id")
                if m.empty:
                    continue
                diffs = (m["nll_a"] - m["nll_b"]).to_numpy(dtype=np.float64)
                st = _paired_wilcoxon_median(
                    diffs, n_bootstrap=n_bootstrap, seed=seed, equiv_margin=equiv_margin
                )
                hmb = m["block"] == "offshore_half_moon_bay"
                bod = m["block"] == "offshore_bodega_head"
                rows.append(
                    {
                        "family": "familyN_primary",
                        "contrast": f"{strat}: k={k_val:g} - k=0",
                        "strategy": strat,
                        "kappa": float(k_val),
                        "budget_m": int(b_int),
                        **st,
                        "median_hmb": float(np.median(diffs[hmb])) if np.any(hmb) else float("nan"),
                        "median_bodega": (
                            float(np.median(diffs[bod])) if np.any(bod) else float("nan")
                        ),
                    }
                )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = _holm_adjust(df["p_raw"].to_numpy(dtype=np.float64))
    return df


def compute_family_N_prime(
    summary_df: pd.DataFrame,
    kappas: Sequence[float],
    budgets: Sequence[int],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    equiv_margin: float = 0.01,
) -> pd.DataFrame:
    """Family N' (exploratory, 6 tests, Holm): [thesis - lm]_kappa - [thesis - lm]_0."""
    win_df = summary_df.groupby(
        ["kappa", "strategy", "block", "window_id", "budget_m"], as_index=False
    )["nll"].mean()

    rows: list[dict[str, Any]] = []
    for k_val in kappas:
        for b_int in budgets:
            th_k = win_df[
                (win_df["kappa"] == k_val)
                & (win_df["strategy"] == "thesis_hybrid")
                & (win_df["budget_m"] == b_int)
            ]
            lm_k = win_df[
                (win_df["kappa"] == k_val)
                & (win_df["strategy"] == "lawnmower")
                & (win_df["budget_m"] == b_int)
            ]
            th_0 = win_df[
                (win_df["kappa"] == 0.0)
                & (win_df["strategy"] == "thesis_hybrid")
                & (win_df["budget_m"] == b_int)
            ]
            lm_0 = win_df[
                (win_df["kappa"] == 0.0)
                & (win_df["strategy"] == "lawnmower")
                & (win_df["budget_m"] == b_int)
            ]
            mk = th_k.merge(lm_k, on=["block", "window_id", "budget_m"], suffixes=("_th", "_lm"))
            m0 = th_0.merge(lm_0, on=["block", "window_id", "budget_m"], suffixes=("_th", "_lm"))
            m = mk.merge(m0, on=["block", "window_id", "budget_m"], suffixes=("_k", "_0"))
            m = m.sort_values("window_id")
            if m.empty:
                continue
            gap_k = (m["nll_th_k"] - m["nll_lm_k"]).to_numpy(dtype=np.float64)
            gap_0 = (m["nll_th_0"] - m["nll_lm_0"]).to_numpy(dtype=np.float64)
            diffs = gap_k - gap_0
            st = _paired_wilcoxon_median(
                diffs, n_bootstrap=n_bootstrap, seed=seed, equiv_margin=equiv_margin
            )
            hmb = m["block"] == "offshore_half_moon_bay"
            bod = m["block"] == "offshore_bodega_head"
            rows.append(
                {
                    "family": "familyN_prime_exploratory",
                    "contrast": f"[thesis - lm]_k={k_val:g} - [thesis - lm]_k=0",
                    "kappa": float(k_val),
                    "budget_m": int(b_int),
                    **st,
                    "median_hmb": float(np.median(diffs[hmb])) if np.any(hmb) else float("nan"),
                    "median_bodega": float(np.median(diffs[bod])) if np.any(bod) else float("nan"),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = _holm_adjust(df["p_raw"].to_numpy(dtype=np.float64))
    return df


def plot_m9_nll_curves(
    cfg: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    out_path: Path,
) -> None:
    """Plot window-median NLL vs distance for kappa in {0, 0.001, 0.005} (lawnmower & thesis)."""
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    b_max = max(budgets)
    seeds = [int(s) for s in cfg["seeds"]]
    kappas = [float(k) for k in cfg["drift"]["kappas"]]
    m9_runs = Path(cfg["output_dir"]) / "runs"
    m5_runs = Path(cfg["m5_results_dir"]) / "runs"

    curve_rows: list[dict[str, Any]] = []
    for wrow in eval_wins.itertuples(index=False):
        blk = str(wrow.block)
        wid = str(wrow.window_id)
        for s in seeds:
            for strat in ("lawnmower", "thesis_hybrid"):
                cp0 = (
                    m5_runs / "gp" / blk / wid / f"lawnmower_B{b_max}_seed{s}" / "curve.csv"
                    if strat == "lawnmower"
                    else m5_runs / "gp" / blk / wid / f"thesis_hybrid_seed{s}" / "curve.csv"
                )
                if cp0.exists():
                    for r in pd.read_csv(cp0).itertuples(index=False):
                        curve_rows.append(
                            {
                                "series": f"k0_{strat}",
                                "window_id": wid,
                                "seed": s,
                                "dist_m": round(float(r.dist_m)),
                                "nll": float(r.nll),
                            }
                        )
                for k_val in kappas:
                    ktag = kappa_tag(k_val)
                    cpk = (
                        m9_runs
                        / "gp"
                        / ktag
                        / blk
                        / wid
                        / strat
                        / f"b{b_max}"
                        / f"s{s}"
                        / "curve.csv"
                    )
                    if cpk.exists():
                        for r in pd.read_csv(cpk).itertuples(index=False):
                            curve_rows.append(
                                {
                                    "series": f"{ktag}_{strat}",
                                    "window_id": wid,
                                    "seed": s,
                                    "dist_m": round(float(r.dist_m)),
                                    "nll": float(r.nll),
                                }
                            )

    df = pd.DataFrame(curve_rows)
    win_df = df.groupby(["series", "window_id", "dist_m"], as_index=False)["nll"].mean()
    med_df = win_df.groupby(["series", "dist_m"], as_index=False)["nll"].median()

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=150, sharey=True)
    series_styles = [
        ("k0", "kappa = 0 (M5)", "#1f77b4", "-"),
        ("k0.001", "kappa = 0.001 (0.1%)", "#2ca02c", "--"),
        ("k0.005", "kappa = 0.005 (0.5%)", "#d62728", "-."),
    ]
    for ax, strat, title in (
        (axes[0], "lawnmower", "Lawnmower (B=8000)"),
        (axes[1], "thesis_hybrid", "Thesis-Hybrid (B=8000)"),
    ):
        for tag, lbl, col, ls in series_styles:
            sub = med_df[med_df["series"] == f"{tag}_{strat}"].sort_values("dist_m")
            if sub.empty:
                continue
            ax.plot(sub["dist_m"], sub["nll"], label=lbl, color=col, linestyle=ls, linewidth=2.0)
        for b_int in budgets:
            ax.axvline(b_int, color="#cccccc", linestyle="--", linewidth=0.9, zorder=0)
        ax.set_title(title)
        ax.set_xlabel("Estimated distance traveled (m)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=True, fontsize=9)

    axes[0].set_ylabel("Window-median NLL (nats, n=20 windows)")
    fig.suptitle("M9 Synthetic Navigation Drift (kappa in {0, 0.001, 0.005}, GP T=1)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_m9_analysis(cfg: dict[str, Any], windows_df: pd.DataFrame) -> dict[str, Path]:
    """Run full M9 statistical analysis (Aile N & N'), drift summaries, and figure."""
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(cfg["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    kappas = [float(k) for k in cfg["drift"]["kappas"]]
    stats_cfg = cfg.get("stats", {})
    n_boot = int(stats_cfg.get("n_bootstrap", 10_000))
    boot_seed = int(stats_cfg.get("seed", 42))
    equiv_margin = float(stats_cfg.get("equivalence_margin_nat", 0.01))

    summary_df = collect_m9_summary(cfg, windows_df)
    summary_path = out_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)

    fam_n = compute_family_N(
        summary_df, kappas, budgets, n_bootstrap=n_boot, seed=boot_seed, equiv_margin=equiv_margin
    )
    fam_n_path = out_dir / "stats_familyN.csv"
    fam_n.to_csv(fam_n_path, index=False)

    fam_np = compute_family_N_prime(
        summary_df, kappas, budgets, n_bootstrap=n_boot, seed=boot_seed, equiv_margin=equiv_margin
    )
    fam_np_path = out_dir / "stats_familyN_prime.csv"
    fam_np.to_csv(fam_np_path, index=False)

    fig_path = fig_dir / "m9_nll_curves.png"
    plot_m9_nll_curves(cfg, windows_df, out_path=fig_path)

    return {
        "summary": summary_path,
        "familyN": fam_n_path,
        "familyN_prime": fam_np_path,
        "figure": fig_path,
    }
