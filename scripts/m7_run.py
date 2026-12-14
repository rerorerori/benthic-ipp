"""M7 pilot + K sensitivity + full run driver (docs/specs/07-feature-cover.md, SAPMA-1; AG-15).

Stages (each resumable; finished runs are skipped):
  1. pilot : hmb_p00 & hmb_p01, seed 0, {fcover_hybrid, fcover_ent_hybrid, cover_then_adapt},
             B = 8000 (6 runs) + descriptive K in {16, 64} for fcover_hybrid (4 runs).
             Writes results/m7/pilot_summary.json.
  2. gates : empty k-means cluster -> raises ValueError (STOP); est_full_hours > 8 h -> STOP.
  3. patch : saves ``git diff main`` to results/m7/code_at_launch.patch before full run.
  4. full  : 3 strategies x 20 eval windows x 3 seeds, B = 8000 (180 runs; SAPMA-1).

Usage (repo root):
    uv run python scripts/m7_run.py --config configs/m7.yaml --pilot-only
    uv run python scripts/m7_run.py --config configs/m7.yaml --full-only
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
from benthic.experiments.m7.runner import M7_STRATEGIES, build_m7_jobs, run_m7_jobs_parallel


def _make_logger(log_path: Path):  # type: ignore[no-untyped-def]
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return _log


def _save_code_patch(patch_path: Path) -> None:
    """Save ``git diff main`` snapshot at full-run launch (AG-15)."""
    res = subprocess.run(
        ["git", "diff", "main"],
        capture_output=True,
        text=True,
        check=False,
    )
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_text(res.stdout, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="M7 feature-space coverage pilot + full runner")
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
    fc_cfg = cfg.get("fcover", {})
    max_full_est_h = float(pilot_cfg.get("max_full_est_hours", 8.0))
    all_strats = list(fc_cfg.get("strategies", M7_STRATEGIES))
    summary_path = out_dir / "pilot_summary.json"

    if not args.full_only:
        pilot_seeds = [int(s) for s in pilot_cfg.get("seeds", [0])]
        pilot_jobs = build_m7_jobs(
            cfg,
            windows_df,
            window_role="pilot",
            strategies=all_strats,
            seeds=pilot_seeds,
            subdir_override="pilot",
            overwrite=args.overwrite,
        )
        # Descriptive K sensitivity on pilot windows (fcover_hybrid, K in {16, 64})
        k_sens_vals = [int(k) for k in fc_cfg.get("k_sensitivity", [16, 64])]
        ksens_jobs = []
        for k_val in k_sens_vals:
            ksens_jobs += build_m7_jobs(
                cfg,
                windows_df,
                window_role="pilot",
                strategies=["fcover_hybrid"],
                seeds=pilot_seeds,
                k_clusters_override=k_val,
                subdir_override=f"pilot_k{k_val}",
                overwrite=args.overwrite,
            )

        all_pilot_jobs = pilot_jobs + ksens_jobs
        log(
            f"Pilot start: {len(pilot_jobs)} core + {len(ksens_jobs)} K-sens "
            f"= {len(all_pilot_jobs)} jobs, {n_workers} workers"
        )
        t0 = time.perf_counter()
        pres = run_m7_jobs_parallel(all_pilot_jobs, n_workers=n_workers, log_fn=log)
        pilot_wall_s = time.perf_counter() - t0
        log(f"Pilot finished in {pilot_wall_s / 60.0:.2f} min")

        pdf = pd.DataFrame(pres)
        k_main = int(fc_cfg.get("k_clusters", 32))
        core_df = pdf[pdf["k_clusters"] == k_main]

        n_full_per_strat = int((windows_df["role"] == "eval").sum()) * len(cfg["seeds"])
        mean_elapsed_by_strat: dict[str, float] = {}
        mean_nll_by_strat: dict[str, float] = {}
        for strat in all_strats:
            sub = core_df[core_df["strategy"] == strat]
            mean_elapsed_by_strat[strat] = float(sub["elapsed_s"].mean())
            mean_nll_by_strat[strat] = float(sub["final_nll"].mean())

        est_hours_by_strat = {
            s: float(mean_elapsed_by_strat[s] * n_full_per_strat / n_workers / 3600.0)
            for s in all_strats
        }
        est_full_h = float(sum(est_hours_by_strat.values()))
        stop_over_8h = bool(est_full_h > max_full_est_h)

        # K sensitivity summary on pilot windows (K in {16, 32, 64})
        k_sens_summary: dict[str, dict[str, float]] = {}
        for k_val in sorted([k_main, *k_sens_vals]):
            sub = pdf[(pdf["strategy"] == "fcover_hybrid") & (pdf["k_clusters"] == k_val)]
            k_sens_summary[str(k_val)] = {
                "mean_final_nll": float(sub["final_nll"].mean()),
                "mean_final_acc": float(sub["final_acc"].mean()),
                "mean_n_clusters_obs": float(sub["final_n_clusters_obs"].mean()),
                "mean_pi_cover": float(sub["final_pi_cover"].mean()),
            }

        summary = {
            "n_pilot_core_jobs": len(pilot_jobs),
            "n_pilot_ksens_jobs": len(ksens_jobs),
            "pilot_wall_s": round(pilot_wall_s, 2),
            "n_workers": n_workers,
            "n_full_jobs": len(all_strats) * n_full_per_strat,
            "mean_elapsed_s_by_strategy": mean_elapsed_by_strat,
            "mean_final_nll_by_strategy": mean_nll_by_strat,
            "est_full_hours_by_strategy": est_hours_by_strat,
            "est_full_hours_total": round(est_full_h, 3),
            "stop_over_8h": stop_over_8h,
            "empty_clusters_found": False,
            "k_sensitivity_fcover_hybrid": k_sens_summary,
            "sapma": [
                "SAPMA-1 (pre-approved): cover_then_adapt runs at B=8000 only (60 runs, "
                "total 180 runs; Aile F' has 5 tests)."
            ],
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"Pilot summary: {json.dumps(summary)}")

        if stop_over_8h:
            log(f"STOP (Spec 07 Sec. 4): est_full_hours={est_full_h:.2f}h > {max_full_est_h:.1f}h.")
            return
        if args.pilot_only:
            return
    elif summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("stop_over_8h", False):
            log("STOP: pilot_summary.json indicates stop_over_8h=True.")
            return

    # ---- Full run ----
    _save_code_patch(out_dir / "code_at_launch.patch")
    log(f"Saved git diff main snapshot to {out_dir / 'code_at_launch.patch'}")

    full_jobs = build_m7_jobs(
        cfg,
        windows_df,
        window_role="eval",
        strategies=all_strats,
        subdir_override="runs",
        overwrite=args.overwrite,
    )
    log(f"Full run start: {len(full_jobs)} jobs, strategies={all_strats}, {n_workers} workers")
    t0 = time.perf_counter()
    fres = run_m7_jobs_parallel(full_jobs, n_workers=n_workers, log_fn=log)
    full_wall_h = (time.perf_counter() - t0) / 3600.0
    pd.DataFrame(fres).to_csv(out_dir / "full_run_log.csv", index=False)
    active_elapsed = [r["elapsed_s"] for r in fres if not r["skipped"]]
    mean_el = float(np.mean(active_elapsed)) if active_elapsed else 0.0
    log(f"Full run DONE in {full_wall_h:.2f} h (mean active elapsed={mean_el:.1f}s)")


if __name__ == "__main__":
    main()
