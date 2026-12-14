"""CLI entrypoint to run the full M5b experiment suite in priority order (CPU, resumable).

Usage (from worktree root):
    uv run python scripts/m5b_run.py --config configs/m5b.yaml
    uv run python scripts/m5b_run.py --config configs/m5b.yaml --conditions T05 T2 CV
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m5b.runner import build_m5b_jobs, run_m5b_jobs_parallel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full M5b calibration-aware IPP experiments.")
    add_config_args(parser)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="Optional subset of condition codes to run (defaults to config.conditions).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing runs.")
    args = parser.parse_args()
    cfg = load_config(args.config, overrides=args.overrides)

    conds = args.conditions if args.conditions is not None else [str(c) for c in cfg["conditions"]]
    windows_df = pd.read_csv(cfg["windows_csv"])
    jobs = build_m5b_jobs(
        cfg, windows_df, condition_codes=conds, window_role="eval", overwrite=args.overwrite
    )
    n_workers = int(cfg["runtime"]["n_workers"])

    t0 = time.perf_counter()
    print(
        f"Launching {len(jobs)} M5b jobs for conditions={conds} with n_workers={n_workers}...",
        flush=True,
    )
    results = run_m5b_jobs_parallel(jobs, n_workers=n_workers)
    elapsed_m = (time.perf_counter() - t0) / 60.0

    n_skip = sum(1 for r in results if r["skipped"])
    n_run = len(results) - n_skip
    out_log = Path(cfg["output_dir"]) / "run_timings.csv"
    out_log.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(out_log, index=False)
    print(
        f"Completed {n_run} new M5b runs ({n_skip} skipped) in {elapsed_m:.2f} min -> {out_log}."
    )


if __name__ == "__main__":
    main()
