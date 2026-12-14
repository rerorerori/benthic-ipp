"""M6 pilot + full run driver (docs/specs/06-rollout.md Sec. 4 & 5; AG-14).

Stages (each resumable; finished runs are skipped):
  1. pilot : hmb_p00 & hmb_p01, seed 0, {rollout_hybrid, rollout_hybrid_d1, rollout_hybrid_lab},
             B = 8000 (6 runs). Writes results/m6/pilot_summary.json.
  2. gates :
       (a) _lab mean replan time > 10 s -> drop _lab, record SAPMA, continue primary + d1.
       (b) full estimated wall time > 8 h -> STOP and report.
  3. patch : saves ``git diff main`` to results/m6/code_at_launch.patch before full run.
  4. full  : remaining strategies x 20 eval windows x 3 seeds, B = 8000 (up to 180 runs).

Usage (repo root):
    uv run python scripts/m6_run.py --config configs/m6.yaml --pilot-only
    uv run python scripts/m6_run.py --config configs/m6.yaml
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
from benthic.experiments.m6.runner import M6_STRATEGIES, build_m6_jobs, run_m6_jobs_parallel


def _make_logger(log_path: Path):  # type: ignore[no-untyped-def]
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return _log


def _save_code_patch(patch_path: Path) -> None:
    """Save ``git diff main`` snapshot at full-run launch (AG-14)."""
    res = subprocess.run(
        ["git", "diff", "main"],
        capture_output=True,
        text=True,
        check=False,
    )
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    patch_path.write_text(res.stdout, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="M6 rollout pilot + full experiment runner")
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
    max_lab_replan_s = float(pilot_cfg.get("max_lab_replan_s", 10.0))
    max_full_est_h = float(pilot_cfg.get("max_full_est_hours", 8.0))
    all_strats = list(cfg.get("rollout", {}).get("strategies", M6_STRATEGIES))

    full_strategies = list(all_strats)
    summary_path = out_dir / "pilot_summary.json"

    if not args.full_only:
        pilot_seeds = [int(s) for s in pilot_cfg.get("seeds", [0])]
        pilot_jobs = build_m6_jobs(
            cfg,
            windows_df,
            window_role="pilot",
            strategies=all_strats,
            seeds=pilot_seeds,
            subdir_override="pilot",
            overwrite=args.overwrite,
        )
        log(f"Pilot start: {len(pilot_jobs)} jobs, {n_workers} workers")
        t0 = time.perf_counter()
        pres = run_m6_jobs_parallel(pilot_jobs, n_workers=n_workers, log_fn=log)
        pilot_wall_s = time.perf_counter() - t0
        log(f"Pilot finished in {pilot_wall_s / 60.0:.2f} min")

        pdf = pd.DataFrame(pres)
        mean_elapsed_by_strat: dict[str, float] = {}
        mean_replan_by_strat: dict[str, float] = {}
        mean_nll_by_strat: dict[str, float] = {}
        n_full_per_strat = int((windows_df["role"] == "eval").sum()) * len(cfg["seeds"])

        for strat in all_strats:
            sub = pdf[pdf["strategy"] == strat]
            mean_elapsed_by_strat[strat] = float(sub["elapsed_s"].mean())
            mean_replan_by_strat[strat] = float(sub["mean_replan_s"].mean())
            mean_nll_by_strat[strat] = float(sub["final_nll"].mean())

        lab_replan_s = mean_replan_by_strat.get("rollout_hybrid_lab", 0.0)
        drop_lab = bool("rollout_hybrid_lab" in full_strategies and lab_replan_s > max_lab_replan_s)
        sapma: list[str] = []
        if drop_lab:
            full_strategies = [s for s in full_strategies if s != "rollout_hybrid_lab"]
            sapma.append(
                f"rollout_hybrid_lab mean_replan_s={lab_replan_s:.3f}s > {max_lab_replan_s}s "
                "-> dropped _lab (Spec 06 Sec. 4 rule a)"
            )

        est_hours_by_strat = {
            s: float(mean_elapsed_by_strat[s] * n_full_per_strat / n_workers / 3600.0)
            for s in all_strats
        }
        est_full_h = float(sum(est_hours_by_strat[s] for s in full_strategies))
        stop_over_8h = bool(est_full_h > max_full_est_h)

        summary = {
            "n_pilot_jobs": len(pilot_jobs),
            "pilot_wall_s": round(pilot_wall_s, 2),
            "n_workers": n_workers,
            "mean_elapsed_s_by_strategy": mean_elapsed_by_strat,
            "mean_replan_s_by_strategy": mean_replan_by_strat,
            "mean_final_nll_by_strategy": mean_nll_by_strat,
            "est_full_hours_by_strategy": est_hours_by_strat,
            "est_full_hours_selected": round(est_full_h, 3),
            "drop_lab": drop_lab,
            "stop_over_8h": stop_over_8h,
            "full_strategies": full_strategies,
            "sapma": sapma,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"Pilot summary: {json.dumps(summary)}")

        if stop_over_8h:
            log(
                f"STOP (Spec 06 Sec. 4 rule b): est_full_hours={est_full_h:.2f}h > "
                f"{max_full_est_h:.1f}h."
            )
            return
        if args.pilot_only:
            return
    elif summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("stop_over_8h", False):
            log("STOP: pilot_summary.json indicates stop_over_8h=True.")
            return
        full_strategies = list(summary.get("full_strategies", full_strategies))

    # ---- Full run ----
    _save_code_patch(out_dir / "code_at_launch.patch")
    log(f"Saved git diff main snapshot to {out_dir / 'code_at_launch.patch'}")

    full_jobs = build_m6_jobs(
        cfg,
        windows_df,
        window_role="eval",
        strategies=full_strategies,
        subdir_override="runs",
        overwrite=args.overwrite,
    )
    log(f"Full run start: {len(full_jobs)} jobs, strategies={full_strategies}, {n_workers} workers")
    t0 = time.perf_counter()
    fres = run_m6_jobs_parallel(full_jobs, n_workers=n_workers, log_fn=log)
    full_wall_h = (time.perf_counter() - t0) / 3600.0
    pd.DataFrame(fres).to_csv(out_dir / "full_run_log.csv", index=False)
    active_elapsed = [r["elapsed_s"] for r in fres if not r["skipped"]]
    mean_el = float(np.mean(active_elapsed)) if active_elapsed else 0.0
    log(f"Full run DONE in {full_wall_h:.2f} h (mean active elapsed={mean_el:.1f}s)")


if __name__ == "__main__":
    main()
