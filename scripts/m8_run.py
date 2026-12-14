"""M8 pilot + full run driver (docs/specs/08-learned-features.md Sec. 4; AG-16).

Stages (each resumable; finished runs are skipped):
  1. pilot : hmb_p00 & hmb_p01, seed 0, Z & HZ, lawnmower B=8000 + thesis_hybrid (8 runs).
             Checks finite NLL convergence and estimates full-run time (600 runs).
             If est > 10 h: first drop entropy_greedy (SAPMA), then seeds 3 -> 2 (SAPMA).
             Writes results/m8/pilot_summary.json.
  2. patch : saves ``git diff main`` to results/m8/code_at_launch.patch before full run.
  3. full  : Z & HZ x 20 eval windows x seeds x (lawnmower 3 budgets + thesis_hybrid +
             entropy_greedy). Optional ``--also-h-intersect`` runs H on the 5 windows with
             non-zero H vs Z valid-cell difference if approved.

Usage (repo root):
    uv run python scripts/m8_run.py --config configs/m8.yaml --pilot-only
    uv run python scripts/m8_run.py --config configs/m8.yaml --full-only
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m8.runner import build_m8_jobs, run_m8_jobs_parallel


def _make_logger(log_path: Path):  # type: ignore[no-untyped-def]
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return _log


def _save_code_patch(patch_path: Path) -> None:
    res = subprocess.run(["git", "diff", "main"], capture_output=True, text=True, check=False)
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_text(res.stdout, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="M8 learned features pilot + full runner")
    add_config_args(parser)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--full-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--h-intersect-windows",
        type=str,
        default="",
        help="Optional comma-separated window_ids to also run H on Z-intersection mask.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    n_workers = int(cfg["runtime"]["n_workers"])
    windows_df = pd.read_csv(cfg["windows_csv"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log = _make_logger(out_dir / "run.log")

    pilot_cfg = cfg["pilot"]
    max_full_est_h = float(pilot_cfg.get("max_full_est_hours", 10.0))
    fsets = list(cfg.get("feature_sets", ["Z", "HZ"]))
    all_strats = list(cfg.get("strategies", ["lawnmower", "thesis_hybrid", "entropy_greedy"]))
    all_seeds = [int(s) for s in cfg["seeds"]]
    summary_path = out_dir / "pilot_summary.json"

    full_strategies = list(all_strats)
    full_seeds = list(all_seeds)

    if not args.full_only:
        pilot_seeds = [int(s) for s in pilot_cfg.get("seeds", [0])]
        pilot_strats = list(pilot_cfg.get("strategies", ["lawnmower", "thesis_hybrid"]))
        b_max = max(float(b) for b in cfg["budgets_m"])
        pilot_jobs = build_m8_jobs(
            cfg,
            windows_df,
            window_role="pilot",
            feature_sets=fsets,
            strategies=pilot_strats,
            seeds=pilot_seeds,
            lawnmower_budgets=[b_max],
            subdir_override="pilot",
            overwrite=args.overwrite,
        )
        log(f"Pilot start: {len(pilot_jobs)} jobs, {n_workers} workers")
        t0 = time.perf_counter()
        pres = run_m8_jobs_parallel(pilot_jobs, n_workers=n_workers, log_fn=log)
        pilot_wall_s = time.perf_counter() - t0
        log(f"Pilot finished in {pilot_wall_s / 60.0:.2f} min")

        pdf = pd.DataFrame(pres)
        all_finite = bool(all(math.isfinite(float(v)) for v in pdf["final_nll"]))
        mean_elapsed_by_set: dict[str, float] = {}
        mean_refit_by_set: dict[str, float] = {}
        for fset in fsets:
            sub = pdf[pdf["feature_set"] == fset]
            mean_elapsed_by_set[fset] = float(sub["elapsed_s"].mean())
            mean_refit_by_set[fset] = float(sub["mean_refit_s"].mean())

        # Estimate full run (note: B=4000 lawnmower ~0.5x B=8000, B=5500 ~0.7x B=8000)
        n_eval = int((windows_df["role"] == "eval").sum())
        h_inter_wins = list(cfg.get("h_intersect_windows", []))
        n_h_inter = len(h_inter_wins)

        def _est_hours(strats: list[str], seeds: list[int]) -> float:
            # Weight per window*seed*set: lawnmower(4000=0.55, 5500=0.72, 8000=1.0) + adaptive(1.0)
            equiv_runs_per_ws = 0.0
            for st in strats:
                if st == "lawnmower":
                    equiv_runs_per_ws += 0.55 + 0.72 + 1.0
                else:
                    equiv_runs_per_ws += 1.0
            total_s = sum(
                mean_elapsed_by_set[fs] * n_eval * len(seeds) * equiv_runs_per_ws for fs in fsets
            )
            # Conservative estimate for H_intersect runs using Z elapsed time
            z_ref_s = mean_elapsed_by_set.get(
                "Z", float(np.mean(list(mean_elapsed_by_set.values())))
            )
            total_s += z_ref_s * n_h_inter * len(seeds) * equiv_runs_per_ws
            return float(total_s / n_workers / 3600.0)

        sapma: list[str] = []
        est_full_h = _est_hours(full_strategies, full_seeds)
        if est_full_h > max_full_est_h and "entropy_greedy" in full_strategies:
            full_strategies = [s for s in full_strategies if s != "entropy_greedy"]
            sapma.append(
                f"est_full_h={est_full_h:.2f}h > {max_full_est_h}h -> dropped entropy_greedy"
            )
            est_full_h = _est_hours(full_strategies, full_seeds)
        if est_full_h > max_full_est_h and len(full_seeds) > 2:
            full_seeds = full_seeds[:2]
            sapma.append(f"est_full_h={est_full_h:.2f}h > {max_full_est_h}h -> seeds 3 -> 2")
            est_full_h = _est_hours(full_strategies, full_seeds)

        summary = {
            "n_pilot_jobs": len(pilot_jobs),
            "pilot_wall_s": round(pilot_wall_s, 2),
            "n_workers": n_workers,
            "all_finite_nll": all_finite,
            "mean_elapsed_s_by_set": mean_elapsed_by_set,
            "mean_refit_s_by_set": mean_refit_by_set,
            "est_full_hours_selected": round(est_full_h, 3),
            "full_strategies": full_strategies,
            "full_seeds": full_seeds,
            "sapma": sapma,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"Pilot summary: {json.dumps(summary)}")

        if not all_finite:
            log("STOP (Spec 08 Sec. 3): non-finite NLL in pilot.")
            return
        if args.pilot_only:
            return
    elif summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not summary.get("all_finite_nll", True):
            log("STOP: pilot_summary.json indicates non-finite NLL.")
            return
        full_strategies = list(summary.get("full_strategies", full_strategies))
        full_seeds = [int(s) for s in summary.get("full_seeds", full_seeds)]

    # ---- Full run ----
    _save_code_patch(out_dir / "code_at_launch.patch")
    log(f"Saved git diff main snapshot to {out_dir / 'code_at_launch.patch'}")

    full_jobs = build_m8_jobs(
        cfg,
        windows_df,
        window_role="eval",
        feature_sets=fsets,
        strategies=full_strategies,
        seeds=full_seeds,
        subdir_override="runs",
        overwrite=args.overwrite,
    )
    h_wids = (
        [w.strip() for w in args.h_intersect_windows.split(",") if w.strip()]
        if args.h_intersect_windows.strip()
        else list(cfg.get("h_intersect_windows", []))
    )
    if h_wids:
        full_jobs += build_m8_jobs(
            cfg,
            windows_df,
            window_role="eval",
            feature_sets=["H_intersect"],
            strategies=full_strategies,
            seeds=full_seeds,
            window_ids=h_wids,
            intersect_ssl_valid=True,
            subdir_override="runs",
            overwrite=args.overwrite,
        )

    log(
        f"Full run start: {len(full_jobs)} jobs, sets={fsets}, "
        f"strategies={full_strategies}, seeds={full_seeds}, {n_workers} workers"
    )
    t0 = time.perf_counter()
    fres = run_m8_jobs_parallel(full_jobs, n_workers=n_workers, log_fn=log)
    full_wall_h = (time.perf_counter() - t0) / 3600.0
    pd.DataFrame(fres).to_csv(out_dir / "full_run_log.csv", index=False)
    active_elapsed = [r["elapsed_s"] for r in fres if not r["skipped"]]
    mean_el = float(np.mean(active_elapsed)) if active_elapsed else 0.0
    log(f"Full run DONE in {full_wall_h:.2f} h (mean active elapsed={mean_el:.1f}s)")


if __name__ == "__main__":
    main()
