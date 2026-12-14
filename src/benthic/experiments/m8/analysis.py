"""Statistical analysis, leakage/mask audits, and NLL-distance figure for M8.

Implements pre-registered Spec 08 §6:
    - Family L (primary, 6 tests, Holm): lawnmower {Z - H, HZ - H} x {4000, 5500, 8000} m.
    - Family L' (exploratory, 12 tests, separate Holm): interaction contrasts
      ([strat - lawnmower]_{Z or HZ} - [strat - lawnmower]_H) for
      strat in {thesis_hybrid, entropy_greedy} x {4000, 5500, 8000} m.
    - Exact two-sided Wilcoxon (zsplit), n=20 windows pooled, median diff,
      10,000-resample bootstrap 95% CI of the median (seed 42), ±0.01 nat equivalence.
    - Descriptive: per-region (HMB & Bodega), acc, ece, refit time, T8.1/T8.4 cell drops,
      and HMB CAE train/val tile overlap.
    - Figure: window-median NLL vs distance curves for H, Z, HZ (lawnmower & thesis_hybrid).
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
from benthic.ipp.feature_sets import (  # noqa: E402
    compute_window_tile_leakage,
    load_world_for_feature_set,
)


def _find_h_curve_path(
    m8_runs: Path,
    m5_runs: Path,
    blk: str,
    wid: str,
    strat: str,
    b_int: int,
    b_max: int,
    seed: int,
) -> Path:
    """Use M8 H_intersect run if present, otherwise M5 H run (Spec 08 SAPMA-1)."""
    b_dir = b_int if strat == "lawnmower" else b_max
    m8_h = (
        m8_runs / "gp" / "H_intersect" / blk / wid / strat / f"b{b_dir}" / f"s{seed}" / "curve.csv"
    )
    if m8_h.exists():
        return m8_h
    if strat == "lawnmower":
        return m5_runs / "gp" / blk / wid / f"lawnmower_B{b_int}_seed{seed}" / "curve.csv"
    return m5_runs / "gp" / blk / wid / f"{strat}_seed{seed}" / "curve.csv"


def collect_m8_summary(
    cfg: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    strategies: Sequence[str],
    seeds: Sequence[int],
) -> pd.DataFrame:
    """Load budget-level metrics for H (M5 or M8-intersect), Z, and HZ."""
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    b_max = max(budgets)
    m8_runs = Path(cfg["output_dir"]) / "runs"
    m5_runs = Path(cfg["m5_results_dir"]) / "runs"

    rows: list[dict[str, Any]] = []
    for wrow in eval_wins.itertuples(index=False):
        blk = str(wrow.block)
        wid = str(wrow.window_id)
        for s in seeds:
            for strat in strategies:
                # H (M8 intersection override if present, else M5)
                for b_int in budgets:
                    cp_h = _find_h_curve_path(m8_runs, m5_runs, blk, wid, strat, b_int, b_max, s)
                    if cp_h.exists():
                        cdf = pd.read_csv(cp_h)
                        r = _row_at_budget(cdf, float(b_int))
                        rows.append(
                            {
                                "feature_set": "H",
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
                                "t_refit_mean_s": float(r.get("t_refit_mean_s", float("nan"))),
                            }
                        )

                # Z and HZ from M8
                for fset in cfg.get("feature_sets", ["Z", "HZ"]):
                    if strat == "lawnmower":
                        for b_int in budgets:
                            cp = (
                                m8_runs
                                / "gp"
                                / fset
                                / blk
                                / wid
                                / strat
                                / f"b{b_int}"
                                / f"s{s}"
                                / "curve.csv"
                            )
                            if cp.exists():
                                cdf = pd.read_csv(cp)
                                r = _row_at_budget(cdf, float(b_int))
                                rows.append(
                                    {
                                        "feature_set": fset,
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
                                        "t_refit_mean_s": float(
                                            r.get("t_refit_mean_s", float("nan"))
                                        ),
                                    }
                                )
                    else:
                        cp = (
                            m8_runs
                            / "gp"
                            / fset
                            / blk
                            / wid
                            / strat
                            / f"b{b_max}"
                            / f"s{s}"
                            / "curve.csv"
                        )
                        if cp.exists():
                            cdf = pd.read_csv(cp)
                            for b_int in budgets:
                                r = _row_at_budget(cdf, float(b_int))
                                rows.append(
                                    {
                                        "feature_set": fset,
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
                                        "t_refit_mean_s": float(
                                            r.get("t_refit_mean_s", float("nan"))
                                        ),
                                    }
                                )

    return pd.DataFrame(rows)


def compute_family_L(
    summary_df: pd.DataFrame,
    budgets: Sequence[int],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    equiv_margin: float = 0.01,
) -> pd.DataFrame:
    """Family L (primary, 6 tests, Holm): lawnmower {Z - H, HZ - H} x 3 budgets."""
    win_df = (
        summary_df[summary_df["strategy"] == "lawnmower"]
        .groupby(["feature_set", "block", "window_id", "budget_m"], as_index=False)["nll"]
        .mean()
    )

    rows: list[dict[str, Any]] = []
    for fset in ("Z", "HZ"):
        for b_int in budgets:
            sub_a = win_df[(win_df["feature_set"] == fset) & (win_df["budget_m"] == b_int)]
            sub_b = win_df[(win_df["feature_set"] == "H") & (win_df["budget_m"] == b_int)]
            m = sub_a.merge(
                sub_b, on=["block", "window_id", "budget_m"], suffixes=("_a", "_b")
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
                    "family": "familyL_primary",
                    "contrast": f"lawnmower: {fset} - H",
                    "feature_set": fset,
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


def compute_family_L_prime(
    summary_df: pd.DataFrame,
    strategies: Sequence[str],
    budgets: Sequence[int],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    equiv_margin: float = 0.01,
) -> pd.DataFrame:
    """Family L' (exploratory, up to 12 tests, Holm): [strat - lm]_{Z/HZ} - [strat - lm]_H."""
    win_df = summary_df.groupby(
        ["feature_set", "strategy", "block", "window_id", "budget_m"], as_index=False
    )["nll"].mean()

    rows: list[dict[str, Any]] = []
    adaptive = [s for s in strategies if s != "lawnmower"]
    for strat in adaptive:
        for fset in ("Z", "HZ"):
            for b_int in budgets:
                s_fs = win_df[
                    (win_df["feature_set"] == fset)
                    & (win_df["strategy"] == strat)
                    & (win_df["budget_m"] == b_int)
                ]
                l_fs = win_df[
                    (win_df["feature_set"] == fset)
                    & (win_df["strategy"] == "lawnmower")
                    & (win_df["budget_m"] == b_int)
                ]
                s_h = win_df[
                    (win_df["feature_set"] == "H")
                    & (win_df["strategy"] == strat)
                    & (win_df["budget_m"] == b_int)
                ]
                l_h = win_df[
                    (win_df["feature_set"] == "H")
                    & (win_df["strategy"] == "lawnmower")
                    & (win_df["budget_m"] == b_int)
                ]
                m1 = s_fs.merge(l_fs, on=["block", "window_id", "budget_m"], suffixes=("_s", "_l"))
                m2 = s_h.merge(l_h, on=["block", "window_id", "budget_m"], suffixes=("_s", "_l"))
                m = m1.merge(m2, on=["block", "window_id", "budget_m"], suffixes=("_fs", "_h"))
                m = m.sort_values("window_id")
                if m.empty:
                    continue
                gap_fs = (m["nll_s_fs"] - m["nll_l_fs"]).to_numpy(dtype=np.float64)
                gap_h = (m["nll_s_h"] - m["nll_l_h"]).to_numpy(dtype=np.float64)
                diffs = gap_fs - gap_h
                st = _paired_wilcoxon_median(
                    diffs, n_bootstrap=n_bootstrap, seed=seed, equiv_margin=equiv_margin
                )
                hmb = m["block"] == "offshore_half_moon_bay"
                bod = m["block"] == "offshore_bodega_head"
                rows.append(
                    {
                        "family": "familyL_prime_exploratory",
                        "contrast": f"[{strat} - lm]_{fset} - [{strat} - lm]_H",
                        "strategy": strat,
                        "feature_set": fset,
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


def plot_m8_nll_curves(
    cfg: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    seeds: Sequence[int],
    out_path: Path,
) -> None:
    """Plot window-median NLL vs distance curves for H, Z, HZ (lawnmower & thesis_hybrid)."""
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    b_max = max(budgets)
    m8_runs = Path(cfg["output_dir"]) / "runs"
    m5_runs = Path(cfg["m5_results_dir"]) / "runs"

    curve_rows: list[dict[str, Any]] = []
    for wrow in eval_wins.itertuples(index=False):
        blk = str(wrow.block)
        wid = str(wrow.window_id)
        for s in seeds:
            for strat in ("thesis_hybrid", "lawnmower"):
                # H
                cp_h = _find_h_curve_path(m8_runs, m5_runs, blk, wid, strat, b_max, b_max, s)
                if cp_h.exists():
                    cdf = pd.read_csv(cp_h)
                    for r in cdf.itertuples(index=False):
                        curve_rows.append(
                            {
                                "series": f"H_{strat}",
                                "window_id": wid,
                                "seed": s,
                                "dist_m": round(float(r.dist_m)),
                                "nll": float(r.nll),
                            }
                        )
                # Z and HZ
                for fset in ("Z", "HZ"):
                    cp = (
                        m8_runs
                        / "gp"
                        / fset
                        / blk
                        / wid
                        / strat
                        / f"b{b_max}"
                        / f"s{s}"
                        / "curve.csv"
                    )
                    if cp.exists():
                        cdf = pd.read_csv(cp)
                        for r in cdf.itertuples(index=False):
                            curve_rows.append(
                                {
                                    "series": f"{fset}_{strat}",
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
    colors = {"H": "#1f77b4", "Z": "#d62728", "HZ": "#2ca02c"}
    linestyles = {"H": "-", "Z": "--", "HZ": "-."}

    for ax, strat, title in (
        (axes[0], "lawnmower", "Lawnmower (B=8000)"),
        (axes[1], "thesis_hybrid", "Thesis-Hybrid (B=8000)"),
    ):
        for fset in ("H", "Z", "HZ"):
            sub = med_df[med_df["series"] == f"{fset}_{strat}"].sort_values("dist_m")
            if sub.empty:
                continue
            ax.plot(
                sub["dist_m"],
                sub["nll"],
                label=f"{fset} ({17 if fset == 'H' else (32 if fset == 'Z' else 49)}d)",
                color=colors[fset],
                linestyle=linestyles[fset],
                linewidth=2.0,
            )
        for b_int in budgets:
            ax.axvline(b_int, color="#cccccc", linestyle="--", linewidth=0.9, zorder=0)
        ax.set_title(title)
        ax.set_xlabel("Distance traveled (m)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=True, fontsize=9)

    axes[0].set_ylabel("Window-median NLL (nats, n=20 windows)")
    fig.suptitle("M8 Learned Representations (H vs Z vs HZ, GP T=1)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_m8_analysis(
    cfg: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    strategies: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Path]:
    """Run full M8 statistical analysis (Aile L & L'), mask/leakage audits, and figure."""
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(cfg["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    budgets = [int(round(b)) for b in cfg["budgets_m"]]
    stats_cfg = cfg.get("stats", {})
    n_boot = int(stats_cfg.get("n_bootstrap", 10_000))
    boot_seed = int(stats_cfg.get("seed", 42))
    equiv_margin = float(stats_cfg.get("equivalence_margin_nat", 0.01))

    summary_df = collect_m8_summary(cfg, windows_df, strategies=strategies, seeds=seeds)
    summary_path = out_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)

    fam_l = compute_family_L(
        summary_df, budgets, n_bootstrap=n_boot, seed=boot_seed, equiv_margin=equiv_margin
    )
    fam_l_path = out_dir / "stats_familyL.csv"
    fam_l.to_csv(fam_l_path, index=False)

    fam_lp = compute_family_L_prime(
        summary_df,
        strategies,
        budgets,
        n_bootstrap=n_boot,
        seed=boot_seed,
        equiv_margin=equiv_margin,
    )
    fam_lp_path = out_dir / "stats_familyL_prime.csv"
    fam_lp.to_csv(fam_lp_path, index=False)

    # Mask drop audit (T8.1 / T8.4)
    proc_dir = Path(cfg["processed_dir"])
    drop_rows: list[dict[str, Any]] = []
    for wrow in windows_df.itertuples(index=False):
        _, ms = load_world_for_feature_set(
            proc_dir / str(wrow.block),
            feature_set="Z",
            window=(int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w)),
            feature_bands=cfg.get("feature_bands"),
            n_classes=int(cfg["n_classes"]),
        )
        drop_rows.append({"role": str(wrow.role), "window_id": str(wrow.window_id), **ms})
    drop_path = out_dir / "mask_drop_audit.csv"
    pd.DataFrame(drop_rows).to_csv(drop_path, index=False)

    # Leakage audit (§2)
    leak_path = out_dir / "hmb_tile_leakage.csv"
    leak_df = compute_window_tile_leakage(windows_df, cfg["hmb_tiles_csv"])
    leak_df.to_csv(leak_path, index=False)

    # Descriptive: H_intersect vs M5 H on the 5 dropped-cell windows (Spec 08 SAPMA-1)
    h_inter_wins = list(cfg.get("h_intersect_windows", []))
    hi_rows: list[dict[str, Any]] = []
    m8_runs = out_dir / "runs"
    m5_runs = Path(cfg["m5_results_dir"]) / "runs"
    b_max = max(budgets)
    eval_wins = windows_df[windows_df["window_id"].isin(h_inter_wins)].reset_index(drop=True)
    for strat in strategies:
        for b_int in budgets:
            b_dir = b_int if strat == "lawnmower" else b_max
            win_diffs: list[float] = []
            for wrow in eval_wins.itertuples(index=False):
                blk = str(wrow.block)
                wid = str(wrow.window_id)
                s_diffs: list[float] = []
                for s in seeds:
                    cp_hi = (
                        m8_runs
                        / "gp"
                        / "H_intersect"
                        / blk
                        / wid
                        / strat
                        / f"b{b_dir}"
                        / f"s{s}"
                        / "curve.csv"
                    )
                    cp_m5 = (
                        m5_runs / "gp" / blk / wid / f"lawnmower_B{b_int}_seed{s}" / "curve.csv"
                        if strat == "lawnmower"
                        else m5_runs / "gp" / blk / wid / f"{strat}_seed{s}" / "curve.csv"
                    )
                    if cp_hi.exists() and cp_m5.exists():
                        r_hi = _row_at_budget(pd.read_csv(cp_hi), float(b_int))
                        r_m5 = _row_at_budget(pd.read_csv(cp_m5), float(b_int))
                        s_diffs.append(float(r_hi["nll"]) - float(r_m5["nll"]))
                if s_diffs:
                    win_diffs.append(float(np.mean(s_diffs)))
            if win_diffs:
                hi_rows.append(
                    {
                        "strategy": strat,
                        "budget_m": b_int,
                        "n_windows": len(win_diffs),
                        "median_diff_hi_minus_m5": float(np.median(win_diffs)),
                        "mean_diff_hi_minus_m5": float(np.mean(win_diffs)),
                    }
                )
    hi_desc_path = out_dir / "descriptive_h_intersect_vs_m5.csv"
    pd.DataFrame(hi_rows).to_csv(hi_desc_path, index=False)

    fig_path = fig_dir / "m8_nll_curves.png"
    plot_m8_nll_curves(cfg, windows_df, seeds=seeds, out_path=fig_path)

    return {
        "summary": summary_path,
        "familyL": fam_l_path,
        "familyL_prime": fam_lp_path,
        "mask_drop": drop_path,
        "leakage": leak_path,
        "h_intersect_desc": hi_desc_path,
        "figure": fig_path,
    }
