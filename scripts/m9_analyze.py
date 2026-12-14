"""CLI entry point for M9 statistical analysis and NLL-distance figure.

Usage (repo root):
    uv run python scripts/m9_analyze.py --config configs/m9.yaml
"""

from __future__ import annotations

import argparse

import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m9.analysis import run_m9_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze M9 navigation drift IPP results")
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    windows_df = pd.read_csv(cfg["windows_csv"])
    paths = run_m9_analysis(cfg, windows_df)
    for k, p in paths.items():
        size_kb = p.stat().st_size / 1024.0 if p.exists() else 0.0
        print(f"Saved {k}: {p} ({size_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
