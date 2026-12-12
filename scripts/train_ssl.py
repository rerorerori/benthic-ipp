"""CLI entrypoint to train the M2b self-supervised convolutional autoencoder.

Usage (from repo root):
    uv run python scripts/train_ssl.py --config configs/ssl.yaml --set variant=depth_bs
    uv run python scripts/train_ssl.py --config configs/ssl.yaml --set variant=depth
"""

from __future__ import annotations

import argparse
import logging

from benthic.common.config import add_config_args, load_config
from benthic.features.ssl.train import train_cae


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="Train M2b self-supervised CAE encoder.")
    add_config_args(parser)
    args = parser.parse_args()
    config = load_config(args.config, overrides=args.overrides)
    meta = train_cae(config)
    print(
        f"Finished SSL training ({meta['variant']}): "
        f"best_val_loss={meta['best_val_loss']:.6f} "
        f"@ epoch {meta['best_epoch']}/{meta['max_epochs']}, "
        f"n_params={meta['n_params']}, relief_scale_m={meta['relief_scale_m']:.6f}, "
        f"elapsed={meta['total_elapsed_s']:.1f}s on {meta['device']}"
    )


if __name__ == "__main__":
    main()
