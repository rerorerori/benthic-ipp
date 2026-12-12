"""Publication-quality M5 figures (< 1 MB each): trajectories, curves, paired diffs.

# docs/specs/05-experiments.md §10
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from benthic.experiments.m5.analysis import ADAPTIVE_STRATEGIES, bootstrap_ci  # noqa: E402
from benthic.experiments.m5.models import make_model  # noqa: E402
from benthic.ipp.strategies import build_belief_from_model  # noqa: E402
from benthic.ipp.world import World  # noqa: E402

STRAT_COLORS: dict[str, str] = {
    "lawnmower": "#333333",
    "random": "#7f7f7f",
    "entropy_greedy": "#1f77b4",
    "bald_greedy": "#d62728",
    "thesis_hybrid": "#2ca02c",
}
STRAT_LABELS: dict[str, str] = {
    "lawnmower": "Lawnmower",
    "random": "Random",
    "entropy_greedy": "Entropy-Greedy",
    "bald_greedy": "BALD-Greedy",
    "thesis_hybrid": "Thesis-Hybrid",
}
CLASS_CMAP = ListedColormap(["#d9a05b", "#4c9a7c", "#3b528b"])


def plot_m5_trajectories(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    runs_dir: Path,
    out_path: str | Path,
) -> Path:
    """Plot 1 window per region: label map + 5 strategies (B=8000, seed 0) + final GP entropy."""
    proc_dir = Path(config["processed_dir"])
    eval_wins = windows_df[windows_df["role"] == "eval"]
    blocks = sorted(eval_wins["block"].unique().tolist())
    b_max = int(round(max(float(b) for b in config["budgets_m"])))
    seed = int(config["seeds"][0])

    fig, axes = plt.subplots(
        len(blocks), 2, figsize=(11.0, 4.8 * len(blocks)), dpi=130, squeeze=False
    )
    for r_idx, blk in enumerate(blocks):
        wrow = eval_wins[eval_wins["block"] == blk].iloc[0]
        wid = str(wrow["window_id"])
        win = (int(wrow["row0"]), int(wrow["col0"]), int(wrow["h"]), int(wrow["w"]))
        world = World.from_rasters(
            proc_dir / blk,
            window=win,
            feature_bands=config.get("feature_bands"),
            n_classes=int(config["n_classes"]),
        )
        extent = (0.0, world.width_m, world.height_m, 0.0)

        # Panel 1: Ground-truth habitat + 5 trajectories
        ax0 = axes[r_idx, 0]
        lbl_plot = np.ma.masked_where(~world.valid, world.labels)
        ax0.imshow(lbl_plot, cmap=CLASS_CMAP, vmin=0, vmax=2, extent=extent, alpha=0.65)
        for strat in ("lawnmower", *ADAPTIVE_STRATEGIES):
            tag = (
                f"lawnmower_B{b_max}_seed{seed}" if strat == "lawnmower" else f"{strat}_seed{seed}"
            )
            tpath = runs_dir / "gp" / blk / wid / tag / "trajectory.npz"
            if not tpath.exists():
                continue
            with np.load(tpath) as data:
                wps = np.asarray(data["waypoints"], dtype=np.float64)
            ax0.plot(
                wps[:, 0],
                wps[:, 1],
                color=STRAT_COLORS[strat],
                linewidth=1.3,
                alpha=0.9,
                label=STRAT_LABELS[strat],
            )
        ax0.set_title(f"{blk} ({wid}) — Habitat & B={b_max} m Paths (seed {seed})", fontsize=9.5)
        ax0.set_xlabel("x (m)", fontsize=8.5)
        ax0.set_ylabel("y (m)", fontsize=8.5)
        if r_idx == 0:
            ax0.legend(fontsize=7.5, loc="upper right", framealpha=0.9)

        # Panel 2: Final GP predictive entropy map (bald_greedy, B=8000, seed 0)
        ax1 = axes[r_idx, 1]
        tpath_bg = runs_dir / "gp" / blk / wid / f"bald_greedy_seed{seed}" / "trajectory.npz"
        if tpath_bg.exists():
            with np.load(tpath_bg) as data:
                obs_mask = np.asarray(data["observed_mask"], dtype=bool)
                obs_labels = np.asarray(data["observed_labels"], dtype=np.int64)
                wps_bg = np.asarray(data["waypoints"], dtype=np.float64)
            obs_r, obs_c = np.nonzero(obs_mask)
            gp = make_model("gp", config["models"], seed=seed)
            gp.fit(world.features[obs_r, obs_c], obs_labels[obs_r, obs_c])
            belief = build_belief_from_model(
                gp,
                world,
                n_samples=int(config["mission"]["n_samples"]),
                batch_size=int(config["mission"]["batch_size"]),
            )
            ent_plot = np.ma.masked_where(~world.valid, belief.entropy)
            im = ax1.imshow(ent_plot, cmap="viridis", extent=extent)
            ax1.plot(wps_bg[:, 0], wps_bg[:, 1], color="white", linewidth=1.0, alpha=0.85)
            fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Entropy (nats)")
        ax1.set_title(f"{blk} ({wid}) — Final GP Entropy (BALD-Greedy)", fontsize=9.5)
        ax1.set_xlabel("x (m)", fontsize=8.5)
        ax1.set_ylabel("y (m)", fontsize=8.5)

    fig.suptitle("M5 Trajectories and Final GP Uncertainty Maps (1 km × 1 km Windows)", fontsize=11)
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=130)
    plt.close(fig)
    return out_p


def plot_m5_curves(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    runs_dir: Path,
    out_path: str | Path,
    *,
    model_name: str = "gp",
) -> Path:
    """Plot NLL (a) and ECE (a) vs distance (window mean ± 95% CI); lawnmower budgets as points."""
    eval_wins = windows_df[windows_df["role"] == "eval"]
    blocks = sorted(eval_wins["block"].unique().tolist())
    budgets = [int(round(float(b))) for b in config["budgets_m"]]
    seeds = [int(s) for s in config["seeds"]]

    fig, axes = plt.subplots(
        2, len(blocks), figsize=(5.8 * len(blocks), 7.8), dpi=130, squeeze=False
    )
    for c_idx, blk in enumerate(blocks):
        sub_wins = eval_wins[eval_wins["block"] == blk]
        # Load adaptive curves
        for r_idx, (metric, ylabel) in enumerate(
            [("nll", "NLL (nats, lower better)"), ("ece", "ECE (lower better)")]
        ):
            ax = axes[r_idx, c_idx]
            for strat in ADAPTIVE_STRATEGIES:
                win_curves: list[pd.DataFrame] = []
                for wrow in sub_wins.itertuples(index=False):
                    wid = str(wrow.window_id)
                    seed_dfs: list[pd.DataFrame] = []
                    for s in seeds:
                        p = runs_dir / model_name / blk / wid / f"{strat}_seed{s}" / "curve.csv"
                        if p.exists():
                            seed_dfs.append(pd.read_csv(p)[["dist_m", metric]])
                    if seed_dfs:
                        w_mean = (
                            pd.concat(seed_dfs).groupby("dist_m", as_index=False)[metric].mean()
                        )
                        win_curves.append(w_mean)
                if not win_curves:
                    continue
                all_c = pd.concat(win_curves)
                dists = sorted(all_c["dist_m"].unique().tolist())
                means, lo_s, hi_s = [], [], []
                for d in dists:
                    vals = all_c[np.isclose(all_c["dist_m"], d, atol=1e-6)][metric].to_numpy()
                    means.append(float(np.mean(vals)))
                    lo, hi = bootstrap_ci(vals, n_resamples=2000, seed=42)
                    lo_s.append(lo)
                    hi_s.append(hi)
                col = STRAT_COLORS[strat]
                ax.plot(dists, means, color=col, linewidth=1.6, label=STRAT_LABELS[strat])
                ax.fill_between(dists, lo_s, hi_s, color=col, alpha=0.14)

            # Plot lawnmower at each budget as distinct diamond markers with 95% CI errorbars
            lm_xs, lm_means, lm_lo, lm_hi = [], [], [], []
            for b in budgets:
                w_vals: list[float] = []
                for wrow in sub_wins.itertuples(index=False):
                    wid = str(wrow.window_id)
                    s_vals: list[float] = []
                    for s in seeds:
                        p = (
                            runs_dir
                            / model_name
                            / blk
                            / wid
                            / f"lawnmower_B{b}_seed{s}"
                            / "curve.csv"
                        )
                        if p.exists():
                            s_vals.append(float(pd.read_csv(p).iloc[-1][metric]))
                    if s_vals:
                        w_vals.append(float(np.mean(s_vals)))
                if w_vals:
                    arr = np.array(w_vals, dtype=np.float64)
                    m_val = float(np.mean(arr))
                    lo, hi = bootstrap_ci(arr, n_resamples=2000, seed=42)
                    lm_xs.append(b)
                    lm_means.append(m_val)
                    lm_lo.append(max(0.0, m_val - lo))
                    lm_hi.append(max(0.0, hi - m_val))
            if lm_xs:
                ax.errorbar(
                    lm_xs,
                    lm_means,
                    yerr=[lm_lo, lm_hi],
                    fmt="D",
                    color=STRAT_COLORS["lawnmower"],
                    markersize=6,
                    capsize=4,
                    linewidth=1.4,
                    label="Lawnmower (budget-matched)",
                    zorder=5,
                )
            ax.set_title(f"{blk} — {metric.upper()} ({model_name.upper()})", fontsize=10)
            ax.set_xlabel("Distance traveled (m)", fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(alpha=0.3, linewidth=0.5)
            if r_idx == 0 and c_idx == len(blocks) - 1:
                ax.legend(fontsize=8, framealpha=0.9)

    fig.suptitle(
        f"M5 {model_name.upper()} Learning Curves (Window Mean ± 95% Bootstrap CI, n=10)",
        fontsize=11,
    )
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=130)
    plt.close(fig)
    return out_p


def plot_m5_paired(
    win_df: pd.DataFrame,
    budgets_m: list[int],
    out_path: str | Path,
    *,
    model_name: str = "gp",
) -> Path:
    """Plot per-window paired ΔNLL (adaptive − lawnmower) dots + median per budget and region."""
    sub = win_df[win_df["model"] == model_name]
    blocks = sorted(sub["block"].unique().tolist())

    fig, axes = plt.subplots(
        len(blocks),
        len(budgets_m),
        figsize=(4.0 * len(budgets_m), 4.0 * len(blocks)),
        dpi=130,
        squeeze=False,
    )
    rng = np.random.default_rng(0)

    for r_idx, blk in enumerate(blocks):
        for c_idx, b in enumerate(budgets_m):
            ax = axes[r_idx, c_idx]
            lm = sub[
                (sub["block"] == blk) & (sub["budget_m"] == b) & (sub["strategy"] == "lawnmower")
            ].set_index("window_id")["nll"]

            ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.7)
            for s_idx, strat in enumerate(ADAPTIVE_STRATEGIES):
                st = sub[
                    (sub["block"] == blk) & (sub["budget_m"] == b) & (sub["strategy"] == strat)
                ].set_index("window_id")["nll"]
                common = sorted(set(lm.index).intersection(set(st.index)))
                if not common:
                    continue
                diffs = st.loc[common].to_numpy() - lm.loc[common].to_numpy()
                jitter = rng.uniform(-0.12, 0.12, size=len(diffs))
                col = STRAT_COLORS[strat]
                ax.scatter(
                    np.full(len(diffs), s_idx) + jitter,
                    diffs,
                    color=col,
                    s=28,
                    alpha=0.75,
                    edgecolors="white",
                    linewidths=0.4,
                )
                med = float(np.median(diffs))
                ax.hlines(med, s_idx - 0.25, s_idx + 0.25, color=col, linewidth=2.4)

            ax.set_xticks(range(len(ADAPTIVE_STRATEGIES)))
            ax.set_xticklabels(["Entropy", "BALD", "Hybrid", "Random"], fontsize=8, rotation=15)
            ax.set_title(f"{blk.replace('offshore_', '')} | B={b} m", fontsize=9.5)
            if c_idx == 0:
                ax.set_ylabel("ΔNLL (strategy − lawnmower)", fontsize=8.5)
            ax.grid(axis="y", alpha=0.3, linewidth=0.5)

    fig.suptitle(
        f"M5 {model_name.upper()} Paired Window ΔNLL (< 0 favors adaptive, bar = median)",
        fontsize=11,
    )
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=130)
    plt.close(fig)
    return out_p
