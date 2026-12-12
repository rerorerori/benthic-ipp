"""CLI entrypoint to extract M2b SSL latent rasters (ssl_<variant>.tif) for all blocks.

Usage (from repo root):
    uv run python scripts/extract_ssl.py --config configs/ssl.yaml --set variant=depth_bs
    uv run python scripts/extract_ssl.py --config configs/ssl.yaml --set variant=depth
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from benthic.common.config import add_config_args, load_config
from benthic.features.ssl.extract import extract_block_embeddings


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="Extract M2b SSL latent rasters.")
    add_config_args(parser)
    args = parser.parse_args()
    config = load_config(args.config, overrides=args.overrides)

    proc_dir = Path(config["processed_dir"])
    variant = str(config["variant"])
    out_root = Path(str(config["train"].get("output_root", "results/m2b")))
    ckpt_path = out_root / f"ssl_{variant}" / "ckpt_best.pt"
    ext_cfg = config["extract"]

    for block_name in config["blocks"]:
        block_dir = proc_dir / str(block_name)
        meta = extract_block_embeddings(
            block_dir=block_dir,
            ckpt_path=ckpt_path,
            infer_batch_size=int(ext_cfg["infer_batch_size"]),
            device=str(ext_cfg["device"]),
            compression=str(ext_cfg["compression"]),
        )
        print(
            f"[{meta['block']}:{meta['variant']}] "
            f"valid_cells={meta['n_valid_cells']}/{meta['total_cells']} "
            f"elapsed={meta['elapsed_s']:.2f}s device={meta['device']}"
        )


if __name__ == "__main__":
    main()
