"""CLI entrypoint for M5 pilot timing and hyperparameter selection (HMB pilot windows only).

Usage (from repo root):
    uv run python scripts/m5_pilot.py --config configs/m5.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m5.runner import RunJob, run_jobs_parallel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M5 pilot timing and hyperparameter grid.")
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

    jobs: list[RunJob] = []
    job_tags: list[tuple[str, str, float]] = []

    # 1. Hyperparameter grid on lawnmower B=8000 (3 seeds x 2 pilot windows)
    for n_ind in pilot_cfg["gp_n_inducing_grid"]:
        cfg_g = copy.deepcopy(cfg)
        cfg_g["models"]["gp"]["n_inducing"] = int(n_ind)
        for wrow in pilot_wins.itertuples(index=False):
            win = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
            for s in seeds:
                rdir = (
                    pilot_dir
                    / f"gp_M{int(n_ind)}"
                    / str(wrow.window_id)
                    / f"lawnmower_B{b_int}_s{s}"
                )
                jobs.append(
                    RunJob(
                        model_name="gp",
                        block=str(wrow.block),
                        window_id=str(wrow.window_id),
                        window=win,
                        strategy_name="lawnmower",
                        budget_m=b_max,
                        seed=s,
                        run_dir=rdir,
                        config=cfg_g,
                        overwrite=args.overwrite,
                    )
                )
                job_tags.append(("gp", "grid", float(n_ind)))

    for wd in pilot_cfg["ensemble_wd_grid"]:
        cfg_e = copy.deepcopy(cfg)
        cfg_e["models"]["ensemble"]["weight_decay"] = float(wd)
        for wrow in pilot_wins.itertuples(index=False):
            win = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
            for s in seeds:
                rdir = (
                    pilot_dir / f"ens_wd{wd:g}" / str(wrow.window_id) / f"lawnmower_B{b_int}_s{s}"
                )
                jobs.append(
                    RunJob(
                        model_name="ensemble",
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
                job_tags.append(("ensemble", "grid", float(wd)))

    # 2. Timing check: 1 bald_greedy run on first pilot window (seed 0) for GP and ensemble
    w0 = pilot_wins.iloc[0]
    win0 = (int(w0["row0"]), int(w0["col0"]), int(w0["h"]), int(w0["w"]))
    for m_name in ("gp", "ensemble"):
        rdir = pilot_dir / f"timing_{m_name}" / str(w0["window_id"]) / f"bald_greedy_B{b_int}_s0"
        jobs.append(
            RunJob(
                model_name=m_name,
                block=str(w0["block"]),
                window_id=str(w0["window_id"]),
                window=win0,
                strategy_name="bald_greedy",
                budget_m=b_max,
                seed=0,
                run_dir=rdir,
                config=cfg,
                overwrite=args.overwrite,
            )
        )
        job_tags.append((m_name, "timing_bald", 0.0))

    print(f"Running {len(jobs)} pilot jobs with n_workers={n_workers}...", flush=True)
    # Run sequentially or in parallel — we match results back via run_dir or execute_single_job
    run_jobs_parallel(jobs, n_workers=n_workers)

    # Re-read all pilot curve.csv and trajectory.npz cleanly to build exact summary
    rows: list[dict[str, Any]] = []
    for job, (m_name, kind, param_val) in zip(jobs, job_tags, strict=True):
        cdf = pd.read_csv(job.run_dir / "curve.csv")
        last = cdf.iloc[-1]
        with (job.run_dir / "config.yaml").open("r", encoding="utf-8") as fh:
            import yaml

            snap = yaml.safe_load(fh)
        rows.append(
            {
                "kind": kind,
                "model": m_name,
                "param": param_val,
                "window_id": job.window_id,
                "strategy": job.strategy_name,
                "seed": job.seed,
                "nll": float(last["nll"]),
                "acc": float(last["acc"]),
                "ece": float(last["ece"]),
                "elapsed_s": float(snap["elapsed_s"]),
                "n_refits": int(len(cdf)),
            }
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(pilot_dir / "pilot_results.csv", index=False)

    grid_df = res_df[res_df["kind"] == "grid"]
    summary = grid_df.groupby(["model", "param"], as_index=False).agg(
        mean_nll=("nll", "mean"),
        std_nll=("nll", "std"),
        mean_acc=("acc", "mean"),
        mean_ece=("ece", "mean"),
        mean_elapsed_s=("elapsed_s", "mean"),
    )
    print("\n=== PILOT HYPERPARAMETER SUMMARY (lawnmower B=8000, 2 pilot windows x 3 seeds) ===")
    print(summary.to_string(index=False))

    timing_df = res_df[res_df["kind"] == "timing_bald"]
    print("\n=== PILOT TIMING (bald_greedy B=8000, seed 0) ===")
    print(
        timing_df[["model", "window_id", "elapsed_s", "n_refits", "nll", "acc"]].to_string(
            index=False
        )
    )

    # Best hyperparameters by mean NLL
    gp_best_row = summary[summary["model"] == "gp"].sort_values("mean_nll").iloc[0]
    ens_best_row = summary[summary["model"] == "ensemble"].sort_values("mean_nll").iloc[0]

    # Full experiment runtime estimate (420 runs per model at n_workers):
    # 240 adaptive (B=8000) + 60 lm B=8000 + 60 lm B=5500 (~0.69x) + 60 lm B=4000 (~0.50x)
    # Effective B=8000-equivalent runs per model ≈ 240 + 60 + 41.25 + 30 = 371.25
    eq_runs = 371.25
    gp_est_h = (float(gp_best_row["mean_elapsed_s"]) * eq_runs) / (3600.0 * n_workers)
    ens_est_h = (float(ens_best_row["mean_elapsed_s"]) * eq_runs) / (3600.0 * n_workers)

    pilot_meta = {
        "best_gp_n_inducing": int(gp_best_row["param"]),
        "best_gp_nll": float(gp_best_row["mean_nll"]),
        "best_gp_elapsed_s": float(gp_best_row["mean_elapsed_s"]),
        "best_ens_weight_decay": float(ens_best_row["param"]),
        "best_ens_nll": float(ens_best_row["mean_nll"]),
        "best_ens_elapsed_s": float(ens_best_row["mean_elapsed_s"]),
        "est_gp_hours_parallel": gp_est_h,
        "est_ens_hours_parallel": ens_est_h,
        "est_total_hours_parallel": gp_est_h + ens_est_h,
        "n_workers": n_workers,
    }
    with (pilot_dir / "pilot_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(pilot_meta, fh, indent=2)
    print(
        f"\nEstimated full runtime ({n_workers} workers): "
        f"GP={gp_est_h:.2f}h, Ens={ens_est_h:.2f}h, Total={gp_est_h + ens_est_h:.2f}h"
    )
    print(
        f"Selected: GP n_inducing={pilot_meta['best_gp_n_inducing']}, "
        f"Ensemble weight_decay={pilot_meta['best_ens_weight_decay']}"
    )


if __name__ == "__main__":
    main()
