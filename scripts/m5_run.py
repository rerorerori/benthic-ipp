"""CLI entrypoint to run the full M5 real-data IPP experiment suite (parallel, resumable).

Usage (from repo root):
    uv run python scripts/m5_run.py --config configs/m5.yaml
    uv run python scripts/m5_run.py --config configs/m5.yaml --models gp
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m5.runner import build_eval_jobs, run_jobs_parallel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full M5 IPP experiments (parallel, resumable)."
    )
    add_config_args(parser)
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional subset of models to run (e.g. gp ensemble).",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing completed runs."
    )
    args = parser.parse_args()
    cfg = load_config(args.config, overrides=args.overrides)

    models = (
        args.models if args.models is not None else [str(m) for m in cfg["models"]["run_models"]]
    )
    windows_df = pd.read_csv(cfg["windows_csv"])
    jobs = build_eval_jobs(cfg, windows_df, models=models, overwrite=args.overwrite)
    n_workers = int(cfg["runtime"]["n_workers"])

    t0 = time.perf_counter()
    print(
        f"Launching {len(jobs)} M5 jobs for models={models} with n_workers={n_workers}...",
        flush=True,
    )
    results = run_jobs_parallel(jobs, n_workers=n_workers)
    elapsed_m = (time.perf_counter() - t0) / 60.0

    n_skip = sum(1 for r in results if r["skipped"])
    n_run = len(results) - n_skip
    out_log = Path(cfg["output_dir"]) / "run_timings.csv"
    pd.DataFrame(results).to_csv(out_log, index=False)
    print(f"Completed {n_run} new runs ({n_skip} skipped) in {elapsed_m:.2f} min. Saved {out_log}.")


if __name__ == "__main__":
    main()
