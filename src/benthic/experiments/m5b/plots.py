"""Publication-quality M5b figures (< 1 MB each): temperature, recal, mechanism, EDL.

# docs/specs/05b-calibration.md, Sec. 11
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from benthic.experiments.m5b.conditions import M5B_ADAPTIVE_STRATEGIES  # noqa: E402

STRAT_LABELS: dict[str, str] = {
    "entropy_greedy": "Entropy-Greedy",
    "bald_greedy": "BALD-Greedy",
    "thesis_hybrid": "Thesis-Hybrid",
    "lawnmower": "Lawnmower",
}
COND_COLORS: dict[str, str] = {
    "T05": "#d62728",
    "T2": "#1f77b4",
    "CV": "#2ca02c",
    "OR": "#9467bd",
    "T1": "#333333",
    "EDL": "#ff7f0e",
}


def plot_m5b_temperature(
    summary_df: pd.DataFrame,
    fam_a_df: pd.DataFrame,
    budgets: list[int],
    out_path: str | Path,
    *,
    equiv_margin: float = 0.01,
) -> Path:
    """Plot ΔNLL_recon (T05−T1, T2−T1) per strategy & budget with 95% CI and equivalence band."""
    win_df = summary_df.groupby(["condition", "window_id", "strategy", "budget_m"], as_index=False)[
        "nll_recon"
    ].mean()

    fig, axes = plt.subplots(
        1, len(M5B_ADAPTIVE_STRATEGIES), figsize=(12.5, 4.2), dpi=120, sharey=True
    )
    rng = np.random.default_rng(0)

    for s_idx, strat in enumerate(M5B_ADAPTIVE_STRATEGIES):
        ax = axes[s_idx]
        ax.axhspan(
            -equiv_margin, equiv_margin, color="#dddddd", alpha=0.6, label="±0.01 nat equiv."
        )
        ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)

        for b_idx, b in enumerate(budgets):
            t1 = win_df[
                (win_df["condition"] == "T1")
                & (win_df["strategy"] == strat)
                & (win_df["budget_m"] == b)
            ].set_index("window_id")["nll_recon"]

            for c_off, code in ((-0.16, "T05"), (0.16, "T2")):
                sub = win_df[
                    (win_df["condition"] == code)
                    & (win_df["strategy"] == strat)
                    & (win_df["budget_m"] == b)
                ].set_index("window_id")["nll_recon"]
                common = sorted(set(t1.index).intersection(set(sub.index)))
                if not common:
                    continue
                diffs = sub.loc[common].to_numpy() - t1.loc[common].to_numpy()
                x_pos = b_idx + c_off
                jitter = rng.uniform(-0.04, 0.04, size=len(diffs))
                col = COND_COLORS[code]
                ax.scatter(
                    np.full(len(diffs), x_pos) + jitter,
                    diffs,
                    color=col,
                    s=18,
                    alpha=0.55,
                    edgecolors="none",
                )
                stat_row = fam_a_df[
                    (fam_a_df["contrast"] == f"{code}(nll_recon)-T1(nll_recon)")
                    & (fam_a_df["strategy"] == strat)
                    & (fam_a_df["budget_m"] == b)
                ]
                if len(stat_row) > 0:
                    med = float(stat_row.iloc[0]["median_diff"])
                    lo = float(stat_row.iloc[0]["ci95_lo"])
                    hi = float(stat_row.iloc[0]["ci95_hi"])
                    lbl = f"{code} − T1" if (s_idx == 0 and b_idx == 0) else None
                    ax.errorbar(
                        [x_pos],
                        [med],
                        yerr=[[max(0.0, med - lo)], [max(0.0, hi - med)]],
                        fmt="o",
                        color=col,
                        markersize=5.5,
                        capsize=3.5,
                        linewidth=1.5,
                        label=lbl,
                        zorder=5,
                    )

        ax.set_xticks(range(len(budgets)))
        ax.set_xticklabels([f"{b} m" for b in budgets], fontsize=8.5)
        ax.set_title(STRAT_LABELS[strat], fontsize=10)
        if s_idx == 0:
            ax.set_ylabel("ΔNLL_recon (T − T1, nats)", fontsize=9)
            ax.legend(fontsize=8, framealpha=0.9)
        ax.grid(axis="y", alpha=0.3, linewidth=0.5)

    fig.suptitle(
        "M5b S1: Calibration Intervention Effect on Planning Data Quality (n=20 windows)",
        fontsize=11,
    )
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=120)
    plt.close(fig)
    return out_p


def plot_m5b_recal(
    config: dict[str, Any],
    summary_df: pd.DataFrame,
    windows_df: pd.DataFrame,
    budgets: list[int],
    out_path: str | Path,
) -> Path:
    """Plot (left) CV nll_cal vs T1 nll_recon; (right) log2(T_cv) & log2(T_oracle) vs distance."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=120)

    # Left: median NLL across 20 windows for CV (nll_cal) vs T1 (nll_recon)
    win_df = summary_df.groupby(["condition", "window_id", "strategy", "budget_m"], as_index=False)[
        ["nll_recon", "nll_cal"]
    ].mean()

    x = np.arange(len(M5B_ADAPTIVE_STRATEGIES))
    width = 0.24
    b_max = max(budgets)
    t1_meds, cv_cal_meds, cv_rec_meds = [], [], []
    for strat in M5B_ADAPTIVE_STRATEGIES:
        t1_v = win_df[
            (win_df["condition"] == "T1")
            & (win_df["strategy"] == strat)
            & (win_df["budget_m"] == b_max)
        ]["nll_recon"]
        cv_sub = win_df[
            (win_df["condition"] == "CV")
            & (win_df["strategy"] == strat)
            & (win_df["budget_m"] == b_max)
        ]
        t1_meds.append(float(t1_v.median()) if len(t1_v) else np.nan)
        cv_cal_meds.append(float(cv_sub["nll_cal"].median()) if len(cv_sub) else np.nan)
        cv_rec_meds.append(float(cv_sub["nll_recon"].median()) if len(cv_sub) else np.nan)

    ax0.bar(x - width, t1_meds, width, label="T1 (nll_recon)", color=COND_COLORS["T1"], alpha=0.85)
    ax0.bar(
        x, cv_cal_meds, width, label="CV (nll_cal, reported)", color=COND_COLORS["CV"], alpha=0.85
    )
    ax0.bar(
        x + width, cv_rec_meds, width, label="CV (nll_recon, steering)", color="#88cc88", alpha=0.85
    )
    ax0.set_xticks(x)
    ax0.set_xticklabels([STRAT_LABELS[s] for s in M5B_ADAPTIVE_STRATEGIES], fontsize=8.5)
    ax0.set_ylabel("Median NLL across 20 windows (nats)", fontsize=9)
    ax0.set_title(f"CV vs T1 Map NLL at B={b_max} m", fontsize=10)
    ax0.legend(fontsize=8)
    ax0.grid(axis="y", alpha=0.3, linewidth=0.5)

    # Right: log2(T_cv) vs log2(T_oracle) along mission distance (CV runs)
    m5b_runs = Path(config["output_dir"]) / "runs" / "CV" / "gp"
    eval_wins = windows_df[windows_df["role"] == "eval"]
    seeds = [int(s) for s in config["seeds"]]
    curves: list[pd.DataFrame] = []
    for wrow in eval_wins.itertuples(index=False):
        for strat in M5B_ADAPTIVE_STRATEGIES:
            for s in seeds:
                p = (
                    m5b_runs
                    / str(wrow.block)
                    / str(wrow.window_id)
                    / strat
                    / f"b{b_max}"
                    / f"s{s}"
                    / "curve.csv"
                )
                if p.is_file():
                    cdf = pd.read_csv(p)[["dist_m", "t_cv", "t_oracle"]]
                    curves.append(cdf)
    if curves:
        all_c = pd.concat(curves, ignore_index=True)
        all_c["dist_m"] = all_c["dist_m"].round(0)
        all_c["log2_t_cv"] = np.log2(all_c["t_cv"].clip(lower=1e-6))
        all_c["log2_t_or"] = np.log2(all_c["t_oracle"].clip(lower=1e-6))
        grp = (
            all_c.groupby("dist_m")
            .agg(
                cv_med=("log2_t_cv", "median"),
                cv_q25=("log2_t_cv", lambda v: np.nanquantile(v, 0.25)),
                cv_q75=("log2_t_cv", lambda v: np.nanquantile(v, 0.75)),
                or_med=("log2_t_or", "median"),
                or_q25=("log2_t_or", lambda v: np.nanquantile(v, 0.25)),
                or_q75=("log2_t_or", lambda v: np.nanquantile(v, 0.75)),
            )
            .reset_index()
        )
        ax1.axhline(0.0, color="#333333", linestyle="--", linewidth=0.8)
        ax1.plot(
            grp["dist_m"],
            grp["cv_med"],
            color=COND_COLORS["CV"],
            linewidth=1.8,
            label="log2(T_cv) median",
        )
        ax1.fill_between(
            grp["dist_m"], grp["cv_q25"], grp["cv_q75"], color=COND_COLORS["CV"], alpha=0.18
        )
        ax1.plot(
            grp["dist_m"],
            grp["or_med"],
            color=COND_COLORS["OR"],
            linewidth=1.8,
            label="log2(T_oracle) median",
        )
        ax1.fill_between(
            grp["dist_m"], grp["or_q25"], grp["or_q75"], color=COND_COLORS["OR"], alpha=0.18
        )
    ax1.set_xlabel("Distance traveled (m)", fontsize=9)
    ax1.set_ylabel("log2(Temperature) [0 = T=1]", fontsize=9)
    ax1.set_title("In-Mission Temperature Tracking (median & IQR)", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3, linewidth=0.5)

    fig.suptitle("M5b S2: In-Mission Trajectory-Block CV Recalibration", fontsize=11)
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=120)
    plt.close(fig)
    return out_p


def plot_m5b_mechanism(
    mech_df: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """Plot Jaccard similarity (T05/T2 vs T1) and Spearman rho_ent_err boxplots."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=120)

    sub_t = mech_df[mech_df["condition"].isin(["T05", "T2"])]
    labels_j, data_j = [], []
    for strat in M5B_ADAPTIVE_STRATEGIES:
        for code in ("T05", "T2"):
            vals = sub_t[(sub_t["strategy"] == strat) & (sub_t["condition"] == code)][
                "jaccard_8000"
            ].dropna()
            if len(vals):
                labels_j.append(f"{strat.split('_')[0]}\n{code}")
                data_j.append(vals.to_numpy())
    if data_j:
        ax0.boxplot(data_j, tick_labels=labels_j, showfliers=False)
    ax0.set_ylabel("Observed-Cell Jaccard vs T1 (B=8000 m)", fontsize=9)
    ax0.set_title("Trajectory Divergence under Temperature Perturbation", fontsize=10)
    ax0.grid(axis="y", alpha=0.3, linewidth=0.5)

    labels_r, data_r = [], []
    for code in ("T05", "T2", "CV", "OR"):
        vals = mech_df[mech_df["condition"] == code]["rho_ent_err_mean"].dropna()
        if len(vals):
            labels_r.append(code)
            data_r.append(vals.to_numpy())
    if data_r:
        ax1.boxplot(data_r, tick_labels=labels_r, showfliers=False)
    ax1.set_ylabel("Spearman ρ(entropy, per-cell NLL)", fontsize=9)
    ax1.set_title("Uncertainty–Error Alignment on Unobserved Cells", fontsize=10)
    ax1.grid(axis="y", alpha=0.3, linewidth=0.5)

    fig.suptitle(
        "M5b Mechanism Diagnostics: Trajectory Jaccard & Uncertainty-Error Correlation", fontsize=11
    )
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=120)
    plt.close(fig)
    return out_p


def plot_m5b_edl(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    out_path: str | Path,
) -> Path | None:
    """Plot EDL vs GP NLL curves and observed-cell vacuity K/sum(alpha) along distance."""
    edl_root = Path(config["output_dir"]) / "runs" / "EDL" / "edl"
    if not edl_root.is_dir():
        return None
    m5_gp = Path(config["m5_results_dir"]) / "runs" / "gp"
    eval_wins = windows_df[windows_df["role"] == "eval"]
    seeds = [int(s) for s in config["seeds"]]
    b_max = int(round(max(float(b) for b in config["budgets_m"])))

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=120)
    for strat in M5B_ADAPTIVE_STRATEGIES:
        edl_dfs, gp_dfs = [], []
        for wrow in eval_wins.itertuples(index=False):
            blk, wid = str(wrow.block), str(wrow.window_id)
            for s in seeds:
                pe = edl_root / blk / wid / strat / f"b{b_max}" / f"s{s}" / "curve.csv"
                pg = m5_gp / blk / wid / f"{strat}_seed{s}" / "curve.csv"
                if pe.is_file():
                    edl_dfs.append(pd.read_csv(pe)[["dist_m", "nll_recon", "edl_vacuity_obs"]])
                if pg.is_file():
                    gp_dfs.append(pd.read_csv(pg)[["dist_m", "nll"]])
        if edl_dfs:
            ec_raw = pd.concat(edl_dfs, ignore_index=True)
            ec_raw["dist_m"] = ec_raw["dist_m"].round(0)
            ec = ec_raw.groupby("dist_m").median().reset_index()
            ax0.plot(
                ec["dist_m"],
                ec["nll_recon"],
                linestyle="-",
                linewidth=1.6,
                label=f"EDL {strat.split('_')[0]}",
            )
            ax1.plot(ec["dist_m"], ec["edl_vacuity_obs"], linewidth=1.6, label=STRAT_LABELS[strat])
        if gp_dfs:
            gc_raw = pd.concat(gp_dfs, ignore_index=True)
            gc_raw["dist_m"] = gc_raw["dist_m"].round(0)
            gc = gc_raw.groupby("dist_m").median().reset_index()
            ax0.plot(
                gc["dist_m"],
                gc["nll"],
                linestyle="--",
                linewidth=1.3,
                alpha=0.75,
                label=f"GP {strat.split('_')[0]}",
            )

    ax0.set_xlabel("Distance traveled (m)", fontsize=9)
    ax0.set_ylabel("Median NLL_recon (nats)", fontsize=9)
    ax0.set_title("EDL vs GP (T1) Learning Curves", fontsize=10)
    ax0.legend(fontsize=7.5, ncol=2)
    ax0.grid(alpha=0.3, linewidth=0.5)

    ax1.set_xlabel("Distance traveled (m)", fontsize=9)
    ax1.set_ylabel("Observed-Cell Vacuity K / Σ α", fontsize=9)
    ax1.set_title("EDL Epistemic Vacuity Audit (Spec §4.3)", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3, linewidth=0.5)

    fig.suptitle("M5b S3: Evidential Deep Learning (EDL) Comparison & Vacuity Check", fontsize=11)
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=120)
    plt.close(fig)
    return out_p
