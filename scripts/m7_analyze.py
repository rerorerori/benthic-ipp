"""CLI entry point for M7 statistical analysis, spread metrics, and NLL-distance figure.

Usage (repo root):
    uv run python scripts/m7_analyze.py --config configs/m7.yaml
"""

from __future__ import annotations

import argparse

import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m7.analysis import run_m7_analysis
from benthic.experiments.m7.runner import M7_STRATEGIES


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze M7 feature-space coverage results")
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    windows_df = pd.read_csv(cfg["windows_csv"])
    m7_strats = list(cfg.get("fcover", {}).get("strategies", M7_STRATEGIES))

    paths = run_m7_analysis(cfg, windows_df, m7_strategies=m7_strats)
    for k, p in paths.items():
        size_kb = p.stat().st_size / 1024.0 if p.exists() else 0.0
        print(f"Saved {k}: {p} ({size_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
