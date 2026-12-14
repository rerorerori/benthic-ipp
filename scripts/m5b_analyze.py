"""CLI entrypoint for M5b statistical analysis, mechanism diagnostics, video check, and figures.

Usage (from worktree root):
    uv run python scripts/m5b_analyze.py --config configs/m5b.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m5b.analysis import (
    check_lawnmower_invariance,
    collect_m5b_summaries,
    compute_all_m5b_stats,
    compute_mechanism_table,
    evaluate_m5b_video_buffered,
)
from benthic.experiments.m5b.plots import (
    plot_m5b_edl,
    plot_m5b_mechanism,
    plot_m5b_recal,
    plot_m5b_temperature,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze M5b runs and generate figures.")
    add_config_args(parser)
    parser.add_argument("--skip-video", action="store_true", help="Skip buffered video check.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip figure generation.")
    args = parser.parse_args()
    cfg = load_config(args.config, overrides=args.overrides)

    out_dir = Path(cfg["output_dir"])
    fig_dir = Path(cfg["figures_dir"])
    windows_df = pd.read_csv(cfg["windows_csv"])
    conds = [str(c) for c in cfg["conditions"]]
    budgets = [int(round(float(b))) for b in cfg["budgets_m"]]

    summary_df = collect_m5b_summaries(cfg, windows_df, condition_codes=conds)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    print(f"Saved M5b summary ({len(summary_df)} rows) to {out_dir / 'summary.csv'}")

    # Mandatory Spec §8 check: lawnmower nll_recon invariance across temperatures
    lm_diffs = check_lawnmower_invariance(summary_df)
    print(f"Lawnmower nll_recon invariance PASS (max_abs_diff): {lm_diffs}")

    fam_a, fam_b, sec_df = compute_all_m5b_stats(
        summary_df,
        budgets=budgets,
        equiv_margin=float(cfg["stats"]["equivalence_margin_nat"]),
        n_bootstrap=int(cfg["stats"]["n_bootstrap"]),
        seed=int(cfg["stats"]["seed"]),
    )
    fam_a.to_csv(out_dir / "stats_familyA.csv", index=False)
    fam_b.to_csv(out_dir / "stats_familyB.csv", index=False)
    sec_df.to_csv(out_dir / "stats_secondary.csv", index=False)
    print(f"Saved stats: FamilyA={len(fam_a)}, FamilyB={len(fam_b)}, Secondary={len(sec_df)}")

    mech_conds = [c for c in ("T05", "T2", "CV", "OR") if c in conds]
    mech_df = compute_mechanism_table(cfg, windows_df, condition_codes=mech_conds)
    mech_df.to_csv(out_dir / "mechanism.csv", index=False)
    print(f"Saved mechanism table ({len(mech_df)} rows) to {out_dir / 'mechanism.csv'}")

    if not args.skip_video:
        vid_conds = [c for c in ("T05", "T2", "CV", "OR", "EDL") if c in conds]
        vid_df = evaluate_m5b_video_buffered(cfg, windows_df, condition_codes=vid_conds)
        vid_df.to_csv(out_dir / "video_m5b.csv", index=False)
        print(f"Saved buffered video table ({len(vid_df)} rows) to {out_dir / 'video_m5b.csv'}")

    if not args.skip_plots:
        p1 = plot_m5b_temperature(
            summary_df,
            fam_a,
            budgets,
            fig_dir / "m5b_temperature.png",
            equiv_margin=float(cfg["stats"]["equivalence_margin_nat"]),
        )
        p2 = plot_m5b_recal(cfg, summary_df, windows_df, budgets, fig_dir / "m5b_recal.png")
        p3 = plot_m5b_mechanism(mech_df, fig_dir / "m5b_mechanism.png")
        p4 = plot_m5b_edl(cfg, windows_df, fig_dir / "m5b_edl.png")
        for p in (p1, p2, p3, p4):
            if p is not None:
                print(f"Saved figure: {p} ({p.stat().st_size / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
