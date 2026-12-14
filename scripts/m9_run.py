"""M9 pilot + full run driver (docs/specs/09-nav-drift.md Sec. 4; AG-17).

Stages (each resumable; finished runs are skipped):
  1. pilot : hmb_p00 & hmb_p01, seed 0, kappa=0.005, lawnmower B=8000 & thesis_hybrid (4 runs).
             Gates: est_full_hours > 8 h -> STOP; obs loss rate > 20% -> STOP.
             Writes results/m9/pilot_summary.json.
  2. patch : saves ``git diff main`` to results/m9/code_at_launch.patch before full run.
  3. full  : 2 kappa x 20 eval windows x 3 seeds x (lawnmower 3 budgets + thesis_hybrid) = 480 runs.

Usage (repo root):
    uv run python scripts/m9_run.py --config configs/m9.yaml --pilot-only
    uv run python scripts/m9_run.py --config configs/m9.yaml --full-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m9.runner import build_m9_jobs, run_m9_jobs_parallel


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
    parser = argparse.ArgumentParser(description="M9 navigation drift pilot + full runner")
    add_config_args(parser)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--full-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    n_workers = int(cfg["runtime"]["n_workers"])
    windows_df = pd.read_csv(cfg["windows_csv"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log = _make_logger(out_dir / "run.log")

    pilot_cfg = cfg["pilot"]
    max_full_est_h = float(pilot_cfg.get("max_full_est_hours", 8.0))
    max_loss_rate = float(pilot_cfg.get("max_loss_rate", 0.20))
    summary_path = out_dir / "pilot_summary.json"

    if not args.full_only:
        p_kappa = float(pilot_cfg.get("kappa", 0.005))
        p_seeds = [int(s) for s in pilot_cfg.get("seeds", [0])]
        p_strats = list(pilot_cfg.get("strategies", ["lawnmower", "thesis_hybrid"]))
        b_max = max(float(b) for b in cfg["budgets_m"])
        pilot_jobs = build_m9_jobs(
            cfg,
            windows_df,
            window_role="pilot",
            kappas=[p_kappa],
            strategies=p_strats,
            seeds=p_seeds,
            lawnmower_budgets=[b_max],
            subdir_override="pilot",
            overwrite=args.overwrite,
        )
        log(f"Pilot start: {len(pilot_jobs)} jobs, {n_workers} workers")
        t0 = time.perf_counter()
        pres = run_m9_jobs_parallel(pilot_jobs, n_workers=n_workers, log_fn=log)
        pilot_wall_s = time.perf_counter() - t0
        log(f"Pilot finished in {pilot_wall_s / 60.0:.2f} min")

        pdf = pd.DataFrame(pres)
        mean_elapsed_s = float(pdf["elapsed_s"].mean())
        total_lost = int(pdf["n_lost_true"].sum() + pdf["n_lost_est"].sum())
        total_att = int(total_lost + pdf["n_obs_events"].sum())
        overall_loss_rate = float(total_lost) / float(total_att) if total_att > 0 else 0.0
        max_run_loss_rate = float(pdf["loss_rate"].max())

        # Weight per window*seed*kappa: lawnmower (0.55 + 0.72 + 1.0) + thesis_hybrid (1.0) = 3.27
        n_eval = int((windows_df["role"] == "eval").sum())
        n_k = len(cfg["drift"]["kappas"])
        n_s = len(cfg["seeds"])
        est_full_h = float(mean_elapsed_s * n_eval * n_k * n_s * 3.27 / n_workers / 3600.0)

        stop_over_8h = bool(est_full_h > max_full_est_h)
        stop_loss_rate = bool(max_run_loss_rate > max_loss_rate)

        summary = {
            "n_pilot_jobs": len(pilot_jobs),
            "pilot_wall_s": round(pilot_wall_s, 2),
            "n_workers": n_workers,
            "mean_elapsed_s": mean_elapsed_s,
            "mean_final_drift_m": float(pdf["final_drift_m"].mean()),
            "mean_frac_mislabeled": float(pdf["frac_mislabeled"].mean()),
            "overall_loss_rate": overall_loss_rate,
            "max_run_loss_rate": max_run_loss_rate,
            "est_full_hours": round(est_full_h, 3),
            "stop_over_8h": stop_over_8h,
            "stop_loss_rate": stop_loss_rate,
            "sapma": [
                "SAPMA-1 (pre-approved): out-of-window true cells read from block label.tif "
                "(PaddedLabelGrid); per-run loss gate <= 20%."
            ],
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"Pilot summary: {json.dumps(summary)}")

        if stop_over_8h:
            log(f"STOP (Spec 09 Sec. 4): est_full_hours={est_full_h:.2f}h > {max_full_est_h:.1f}h.")
            return
        if stop_loss_rate:
            log(
                f"STOP (Spec 09 Sec. 4): overall_loss_rate={100 * overall_loss_rate:.2f}% > "
                f"{100 * max_loss_rate:.1f}%."
            )
            return
        if args.pilot_only:
            return
    elif summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("stop_over_8h", False) or summary.get("stop_loss_rate", False):
            log("STOP: pilot_summary.json indicates a STOP condition was triggered.")
            return

    # ---- Full run ----
    _save_code_patch(out_dir / "code_at_launch.patch")
    log(f"Saved git diff main snapshot to {out_dir / 'code_at_launch.patch'}")

    full_jobs = build_m9_jobs(
        cfg,
        windows_df,
        window_role="eval",
        subdir_override="runs",
        overwrite=args.overwrite,
    )
    log(f"Full run start: {len(full_jobs)} jobs, {n_workers} workers")
    t0 = time.perf_counter()
    fres = run_m9_jobs_parallel(full_jobs, n_workers=n_workers, log_fn=log)
    full_wall_h = (time.perf_counter() - t0) / 3600.0
    pd.DataFrame(fres).to_csv(out_dir / "full_run_log.csv", index=False)
    active_elapsed = [r["elapsed_s"] for r in fres if not r["skipped"]]
    mean_el = float(np.mean(active_elapsed)) if active_elapsed else 0.0
    log(f"Full run DONE in {full_wall_h:.2f} h (mean active elapsed={mean_el:.1f}s)")


if __name__ == "__main__":
    main()
