"""CLI entrypoint for M5 statistical analysis, video control, and figures.

Usage (from repo root):
    uv run python scripts/m5_analyze.py --config configs/m5.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m5.analysis import (
    ADAPTIVE_STRATEGIES,
    aggregate_window_means,
    collect_run_summaries,
    compute_bbox_coverage_table,
    compute_paired_family_stats,
    evaluate_video_control,
)
from benthic.experiments.m5.plots import (
    plot_m5_curves,
    plot_m5_paired,
    plot_m5_trajectories,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze M5 IPP runs and generate figures.")
    add_config_args(parser)
    parser.add_argument("--skip-video", action="store_true", help="Skip video control evaluation.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip figure generation.")
    args = parser.parse_args()
    cfg = load_config(args.config, overrides=args.overrides)

    out_dir = Path(cfg["output_dir"])
    runs_dir = out_dir / "runs"
    fig_dir = Path(cfg["figures_dir"])
    windows_df = pd.read_csv(cfg["windows_csv"])
    models = [str(m) for m in cfg["models"]["run_models"]]
    budgets = [int(round(float(b))) for b in cfg["budgets_m"]]
    seeds = [int(s) for s in cfg["seeds"]]
    blocks = sorted(windows_df[windows_df["role"] == "eval"]["block"].unique().tolist())

    n_boot = int(cfg["stats"]["n_bootstrap"])
    stat_seed = int(cfg["stats"]["seed"])

    raw_df = collect_run_summaries(
        runs_dir, windows_df, models=models, budgets_m=budgets, seeds=seeds
    )
    raw_df.to_csv(out_dir / "summary_per_seed.csv", index=False)

    value_cols = [
        "n_obs",
        "acc",
        "macro_f1",
        "nll",
        "brier",
        "ece",
        "acc_unobs",
        "macro_f1_unobs",
        "nll_unobs",
        "brier_unobs",
        "ece_unobs",
        "auc_nll",
    ]
    win_df = aggregate_window_means(
        raw_df,
        group_cols=["model", "block", "window_id", "strategy", "budget_m"],
        value_cols=value_cols,
    )
    win_df.to_csv(out_dir / "summary.csv", index=False)
    print(f"Saved window summary ({len(win_df)} rows) to {out_dir / 'summary.csv'}")

    # Primary family: GP, NLL (a), 4 adaptive vs lawnmower x 3 budgets x 2 regions = 24 tests
    primary_comps = [(s, "lawnmower") for s in ADAPTIVE_STRATEGIES]
    stats_primary = compute_paired_family_stats(
        win_df,
        model_name="gp",
        metric="nll",
        comparisons=primary_comps,
        budgets_m=budgets,
        blocks=blocks,
        family_name="primary_gp_nll",
        n_bootstrap=n_boot,
        seed=stat_seed,
    )
    stats_primary.to_csv(out_dir / "stats_primary.csv", index=False)
    print(f"Saved primary stats ({len(stats_primary)} tests) to {out_dir / 'stats_primary.csv'}")

    # Secondary families (each with its own Holm family per spec §7)
    sec_frames: list[pd.DataFrame] = []
    # 1. GP adaptive-vs-adaptive: thesis_hybrid vs bald_greedy, bald_greedy vs entropy_greedy (NLL)
    sec_frames.append(
        compute_paired_family_stats(
            win_df,
            model_name="gp",
            metric="nll",
            comparisons=[("thesis_hybrid", "bald_greedy"), ("bald_greedy", "entropy_greedy")],
            budgets_m=budgets,
            blocks=blocks,
            family_name="secondary_gp_adaptive_nll",
            n_bootstrap=n_boot,
            seed=stat_seed + 1000,
        )
    )
    # 2. GP ECE (a) and ACC (a) vs lawnmower
    for offset, met in [(2000, "ece"), (3000, "acc")]:
        sec_frames.append(
            compute_paired_family_stats(
                win_df,
                model_name="gp",
                metric=met,
                comparisons=primary_comps,
                budgets_m=budgets,
                blocks=blocks,
                family_name=f"secondary_gp_{met}",
                n_bootstrap=n_boot,
                seed=stat_seed + offset,
            )
        )
    # 3. Ensemble vs lawnmower (if run)
    if "ensemble" in set(win_df["model"].unique()):
        ens_budgets = sorted(win_df[win_df["model"] == "ensemble"]["budget_m"].unique().tolist())
        for offset, met in [(4000, "nll"), (5000, "ece"), (6000, "acc")]:
            sec_frames.append(
                compute_paired_family_stats(
                    win_df,
                    model_name="ensemble",
                    metric=met,
                    comparisons=primary_comps,
                    budgets_m=ens_budgets,
                    blocks=blocks,
                    family_name=f"secondary_ensemble_{met}",
                    n_bootstrap=n_boot,
                    seed=stat_seed + offset,
                )
            )

    stats_secondary = pd.concat(sec_frames, ignore_index=True)
    stats_secondary.to_csv(out_dir / "stats_secondary.csv", index=False)
    print(
        f"Saved secondary stats ({len(stats_secondary)} tests) to {out_dir / 'stats_secondary.csv'}"
    )

    bbox_df = compute_bbox_coverage_table(
        cfg, windows_df, runs_dir, models=models, max_dist_m=float(min(budgets))
    )
    bbox_df.to_csv(out_dir / "bbox_coverage_4000.csv", index=False)
    print(
        f"Saved 4000 m bbox coverage ({len(bbox_df)} rows) to {out_dir / 'bbox_coverage_4000.csv'}"
    )

    if not args.skip_video:
        vid_df = evaluate_video_control(cfg, windows_df, runs_dir, models=models)
        vid_df.to_csv(out_dir / "video.csv", index=False)
        print(f"Saved video control ({len(vid_df)} rows) to {out_dir / 'video.csv'}")

    if not args.skip_plots:
        p1 = plot_m5_trajectories(cfg, windows_df, runs_dir, fig_dir / "m5_trajectories.png")
        p2 = plot_m5_curves(cfg, windows_df, runs_dir, fig_dir / "m5_curves.png", model_name="gp")
        p3 = plot_m5_paired(win_df, budgets, fig_dir / "m5_paired.png", model_name="gp")
        for p in (p1, p2, p3):
            print(f"Saved figure: {p} ({p.stat().st_size / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
