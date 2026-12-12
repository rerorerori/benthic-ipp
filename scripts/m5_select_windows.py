"""CLI entrypoint to deterministically select M5 pilot and evaluation windows.

Usage (from repo root):
    uv run python scripts/m5_select_windows.py --config configs/m5.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m5.windows import select_block_windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Select non-overlapping M5 mission windows.")
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, overrides=args.overrides)

    proc_dir = Path(cfg["processed_dir"])
    win_cfg = cfg["windows"]
    out_csv = Path(cfg["windows_csv"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    dfs: list[pd.DataFrame] = []
    for idx, bentry in enumerate(win_cfg["blocks"]):
        bname = str(bentry["name"])
        df_b = select_block_windows(
            proc_dir / bname,
            win_px=int(win_cfg["win_px"]),
            stride_px=int(win_cfg["stride_px"]),
            min_valid_frac=float(win_cfg["min_valid_frac"]),
            min_class_frac=float(win_cfg["min_class_frac"]),
            n_pilot=int(bentry["n_pilot"]),
            n_eval=int(bentry["n_eval"]),
            n_classes=int(cfg["n_classes"]),
            seed=int(win_cfg["window_seed"]) + idx,
        )
        dfs.append(df_b)

    out_df = pd.concat(dfs, ignore_index=True)
    out_df.to_csv(out_csv, index=False)
    print(f"Saved {len(out_df)} windows to {out_csv}:")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
