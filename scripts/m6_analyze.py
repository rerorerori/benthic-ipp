"""CLI entry point for M6 statistical analysis, spread metrics, and NLL-distance figure.

Usage (repo root):
    uv run python scripts/m6_analyze.py --config configs/m6.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m6.analysis import run_m6_analysis
from benthic.experiments.m6.runner import M6_STRATEGIES


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze M6 rollout experiment results")
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    windows_df = pd.read_csv(cfg["windows_csv"])
    out_dir = Path(cfg["output_dir"])
    pilot_path = out_dir / "pilot_summary.json"
    if pilot_path.exists():
        ps = json.loads(pilot_path.read_text(encoding="utf-8"))
        m6_strats = list(ps.get("full_strategies", M6_STRATEGIES))
    else:
        m6_strats = list(cfg.get("rollout", {}).get("strategies", M6_STRATEGIES))

    paths = run_m6_analysis(cfg, windows_df, m6_strategies=m6_strats)
    for k, p in paths.items():
        size_kb = p.stat().st_size / 1024.0 if p.exists() else 0.0
        print(f"Saved {k}: {p} ({size_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
