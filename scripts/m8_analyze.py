"""CLI entry point for M8 statistical analysis, audits, and NLL-distance figure.

Usage (repo root):
    uv run python scripts/m8_analyze.py --config configs/m8.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m8.analysis import run_m8_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze M8 learned-feature IPP results")
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    windows_df = pd.read_csv(cfg["windows_csv"])
    out_dir = Path(cfg["output_dir"])
    pilot_path = out_dir / "pilot_summary.json"
    if pilot_path.exists():
        ps = json.loads(pilot_path.read_text(encoding="utf-8"))
        strats = list(ps.get("full_strategies", cfg["strategies"]))
        seeds = [int(s) for s in ps.get("full_seeds", cfg["seeds"])]
    else:
        strats = list(cfg["strategies"])
        seeds = [int(s) for s in cfg["seeds"]]

    paths = run_m8_analysis(cfg, windows_df, strategies=strats, seeds=seeds)
    for k, p in paths.items():
        size_kb = p.stat().st_size / 1024.0 if p.exists() else 0.0
        print(f"Saved {k}: {p} ({size_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
