"""CLI entrypoint for M5b pilot: EDL weight_decay grid, timing, recal_skipped, and lawnmower check.

Usage (from worktree root):
    uv run python scripts/m5b_pilot.py --config configs/m5b.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m5b.runner import M5bRunJob, run_m5b_jobs_parallel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M5b pilot (EDL grid + timing + STOP checks).")
    add_config_args(parser)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing pilot runs.")
    args = parser.parse_args()
    cfg = load_config(args.config, overrides=args.overrides)

    windows_df = pd.read_csv(cfg["windows_csv"])
    pilot_wins = windows_df[windows_df["role"] == "pilot"].reset_index(drop=True)
    if len(pilot_wins) == 0:
        raise RuntimeError("No pilot windows found in windows.csv.")

    pilot_cfg = cfg["pilot"]
    pilot_dir = Path(cfg["output_dir"]) / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    b_max = float(pilot_cfg["budget_m"])
    b_int = int(round(b_max))
    seeds = [int(s) for s in pilot_cfg["seeds"]]
    n_workers = int(cfg["runtime"]["n_workers"])

    jobs: list[M5bRunJob] = []
    tags: list[tuple[str, str, float]] = []

    # 1. EDL weight_decay grid on lawnmower B=8000 (2 pilot windows x 3 seeds = 18 jobs)
    for wd in pilot_cfg["edl_wd_grid"]:
        cfg_e = copy.deepcopy(cfg)
        cfg_e["models"]["edl"]["weight_decay"] = float(wd)
        for wrow in pilot_wins.itertuples(index=False):
            win = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
            for s in seeds:
                rdir = (
                    pilot_dir / f"edl_wd{wd:g}" / str(wrow.window_id) / f"lawnmower_b{b_int}_s{s}"
                )
                jobs.append(
                    M5bRunJob(
                        condition_code="EDL",
                        model_name="edl",
                        block=str(wrow.block),
                        window_id=str(wrow.window_id),
                        window=win,
                        strategy_name="lawnmower",
                        budget_m=b_max,
                        seed=s,
                        run_dir=rdir,
                        config=cfg_e,
                        overwrite=args.overwrite,
                    )
                )
                tags.append(("EDL", "edl_grid", float(wd)))

    # 2. Timing + recal_skipped check: T05, T2, CV, EDL bald_greedy B=8000 (both pilot windows, s=0)
    #    plus lawnmower T05 & T2 on hmb_p00 s=0 for lawnmower nll_recon invariance check!
    for wrow in pilot_wins.itertuples(index=False):
        win = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
        for code, mname in (("T05", "gp"), ("T2", "gp"), ("CV", "gp"), ("EDL", "edl")):
            rdir = pilot_dir / f"timing_{code}" / str(wrow.window_id) / f"bald_greedy_b{b_int}_s0"
            jobs.append(
                M5bRunJob(
                    condition_code=code,
                    model_name=mname,
                    block=str(wrow.block),
                    window_id=str(wrow.window_id),
                    window=win,
                    strategy_name="bald_greedy",
                    budget_m=b_max,
                    seed=0,
                    run_dir=rdir,
                    config=cfg,
                    overwrite=args.overwrite,
                )
            )
            tags.append((code, "timing_bald", 0.0))

    w0 = pilot_wins.iloc[0]
    win0 = (int(w0["row0"]), int(w0["col0"]), int(w0["h"]), int(w0["w"]))
    for code in ("T05", "T2"):
        rdir = pilot_dir / f"lm_check_{code}" / str(w0["window_id"]) / f"lawnmower_b{b_int}_s0"
        jobs.append(
            M5bRunJob(
                condition_code=code,
                model_name="gp",
                block=str(w0["block"]),
                window_id=str(w0["window_id"]),
                window=win0,
                strategy_name="lawnmower",
                budget_m=b_max,
                seed=0,
                run_dir=rdir,
                config=cfg,
                overwrite=args.overwrite,
            )
        )
        tags.append((code, "lm_invariance", 0.0))

    print(f"Running {len(jobs)} M5b pilot jobs with n_workers={n_workers}...", flush=True)
    run_m5b_jobs_parallel(jobs, n_workers=n_workers)

    rows: list[dict[str, Any]] = []
    for job, (code, kind, param) in zip(jobs, tags, strict=True):
        cdf = pd.read_csv(job.run_dir / "curve.csv")
        last = cdf.iloc[-1]
        with (job.run_dir / "config.yaml").open("r", encoding="utf-8") as fh:
            snap = yaml.safe_load(fh)
        recal_attempts = int((cdf["dist_m"] >= 1000.0 - 1e-6).sum() // 2) if code == "CV" else 0
        # Exact recal_every_m=1000 points: 1000, 2000, ..., 8000 -> 8 points
        recal_pts = int(
            np.sum(
                np.isclose(cdf["dist_m"].to_numpy() % 1000.0, 0.0, atol=1e-6)
                & (cdf["dist_m"].to_numpy() >= 1000.0 - 1e-6)
            )
        )
        rows.append(
            {
                "kind": kind,
                "condition": code,
                "model": job.model_name,
                "param": param,
                "window_id": job.window_id,
                "strategy": job.strategy_name,
                "seed": job.seed,
                "nll_recon": float(last["nll_recon"]),
                "acc_recon": float(last["acc_recon"]),
                "ece_recon": float(last["ece_recon"]),
                "elapsed_s": float(snap["elapsed_s"]),
                "recal_skipped": int(cdf["recal_skipped"].sum()),
                "recal_points": max(recal_pts, recal_attempts),
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(pilot_dir / "pilot_results.csv", index=False)

    # EDL grid summary
    edl_grid = (
        res_df[res_df["kind"] == "edl_grid"]
        .groupby("param", as_index=False)
        .agg(
            mean_nll=("nll_recon", "mean"),
            median_nll=("nll_recon", "median"),
            mean_acc=("acc_recon", "mean"),
            mean_ece=("ece_recon", "mean"),
            mean_elapsed_s=("elapsed_s", "mean"),
        )
    )
    print("\n=== M5b PILOT: EDL WEIGHT_DECAY GRID (lawnmower B=8000) ===")
    print(edl_grid.to_string(index=False))
    best_edl_row = edl_grid.sort_values("mean_nll").iloc[0]
    best_edl_wd = float(best_edl_row["param"])

    # Timing + CV recal_skipped
    t_df = res_df[res_df["kind"] == "timing_bald"]
    print("\n=== M5b PILOT: TIMING & CV RECAL_SKIPPED (bald_greedy B=8000) ===")
    print(
        t_df[
            ["condition", "window_id", "elapsed_s", "nll_recon", "recal_skipped", "recal_points"]
        ].to_string(index=False)
    )

    cv_rows = t_df[t_df["condition"] == "CV"]
    cv_skip_rate = float(cv_rows["recal_skipped"].sum()) / max(
        float(cv_rows["recal_points"].sum()), 1.0
    )

    # Lawnmower nll_recon invariance check (T05 vs T2 on hmb_p00 s=0)
    lm_t05 = pd.read_csv(
        pilot_dir / "lm_check_T05" / str(w0["window_id"]) / f"lawnmower_b{b_int}_s0" / "curve.csv"
    )
    lm_t2 = pd.read_csv(
        pilot_dir / "lm_check_T2" / str(w0["window_id"]) / f"lawnmower_b{b_int}_s0" / "curve.csv"
    )
    lm_max_diff = float(
        np.max(np.abs(lm_t05["nll_recon"].to_numpy() - lm_t2["nll_recon"].to_numpy()))
    )

    # Runtime estimate for full M5b (n_workers=9)
    # Per condition (20 wins x 3 seeds = 60 per strategy):
    # Full 4-strategy cond (3 adaptive + lm B=4000/5500/8000): ~311.25 B8000-eq runs
    # NZ cond (2 adaptive + lm B=4000/5500/8000) ≈ (2 + 2.19) * 60 = 251.25 B8000-eq runs
    t_gp = float(t_df[t_df["condition"] == "T05"]["elapsed_s"].mean())
    t_cv = float(cv_rows["elapsed_s"].mean())
    t_edl = float(t_df[t_df["condition"] == "EDL"]["elapsed_s"].mean())
    t_ens = 75.0  # measured in M5 (Ensemble B=8000 mean ~75s at n_workers=9)

    est_h = {
        "T05": (311.25 * t_gp) / (3600.0 * n_workers),
        "T2": (311.25 * t_gp) / (3600.0 * n_workers),
        "CV": (311.25 * t_cv) / (3600.0 * n_workers),
        "OR": (311.25 * t_gp) / (3600.0 * n_workers),
        "NZ10": (251.25 * t_gp) / (3600.0 * n_workers),
        "NZ20": (251.25 * t_gp) / (3600.0 * n_workers),
        "EDL": (311.25 * t_edl) / (3600.0 * n_workers),
        "ENS-T05": (311.25 * t_ens) / (3600.0 * n_workers),
        "ENS-T2": (311.25 * t_ens) / (3600.0 * n_workers),
    }
    total_h = sum(est_h.values())

    summary = {
        "best_edl_weight_decay": best_edl_wd,
        "best_edl_mean_nll": float(best_edl_row["mean_nll"]),
        "cv_recal_skipped_rate": cv_skip_rate,
        "lawnmower_nll_recon_max_diff_T05_vs_T2": lm_max_diff,
        "timing_mean_s": {"T05_gp": t_gp, "CV_gp": t_cv, "EDL": t_edl, "ENS_ref": t_ens},
        "est_hours_by_condition": {k: round(v, 2) for k, v in est_h.items()},
        "est_total_hours": round(total_h, 2),
        "n_workers": n_workers,
    }
    with (pilot_dir / "pilot_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\nPilot summary: {json.dumps(summary, indent=2)}")
    if cv_skip_rate > 0.30:
        raise RuntimeError(
            f"STOP CONDITION TRIGGERED: cv_recal_skipped_rate={cv_skip_rate:.2%} > 30%"
        )
    if lm_max_diff > 1e-12:
        raise RuntimeError(
            f"STOP CONDITION TRIGGERED: lawnmower nll_recon diff={lm_max_diff:.3e} > 1e-12"
        )


if __name__ == "__main__":
    main()
