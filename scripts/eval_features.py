"""CLI entrypoint to run M2b feature evaluation, stats, and figures.

Usage (from repo root):
    uv run python scripts/eval_features.py --config configs/eval_features.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from benthic.common.config import add_config_args, load_config
from benthic.features.ssl.evaluate import load_common_tile_dataset, run_feature_evaluation
from benthic.features.ssl.plots import (
    plot_label_curve_nll,
    plot_latent_pca,
    plot_recon_examples,
)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run M2b SSL vs handcrafted feature evaluation.")
    add_config_args(parser)
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating figures after evaluation.",
    )
    args = parser.parse_args()
    config = load_config(args.config, overrides=args.overrides)

    summary = run_feature_evaluation(config)
    print(f"Evaluation complete: {summary}", flush=True)

    if not args.skip_plots:
        proc_dir = Path(config["processed_dir"])
        out_dir = Path(config["output_dir"])
        fig_dir = Path(config["figures_dir"])
        dev_block = str(config["dev_block"])
        test_block = str(config["test_block"])

        dataset = load_common_tile_dataset(
            proc_dir,
            dev_block,
            test_block,
            block_m=float(config.get("block_m", 1000.0)),
            res_m=float(config.get("res_m", 5.0)),
        )
        n_train_all = len(dataset["splits"]["hmb_train"]["y"])

        p1 = plot_latent_pca(dataset, fig_dir / "m2b_latent_pca.png")
        p2 = plot_label_curve_nll(
            out_dir / "metrics.csv", n_train_all, fig_dir / "m2b_label_curve_nll.png"
        )
        p3 = plot_recon_examples(
            proc_dir / dev_block,
            Path(config["ssl_ckpt_depth_bs"]),
            fig_dir / "m2b_recon_examples.png",
        )
        for p in (p1, p2, p3):
            size_kb = p.stat().st_size / 1024.0
            print(f"Saved figure: {p} ({size_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
