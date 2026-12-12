"""CLI entry point to sequentially download and verify USGS CSMP manifest files."""

from __future__ import annotations

import argparse
from pathlib import Path

from benthic.data.download import download_manifest


def main() -> None:
    """Download manifest files into data/raw/<block>/ and report sizes and SHA256."""
    parser = argparse.ArgumentParser(
        description="Sequentially download approved files from a benthic-ipp data manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/data_manifest.yaml"),
        help="Path to data_manifest.yaml.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination root directory for raw downloads.",
    )
    parser.add_argument(
        "--block",
        type=str,
        default=None,
        help="Optional block name to download only a single block.",
    )
    args = parser.parse_args()

    records = download_manifest(
        manifest_path=args.manifest,
        raw_dir=args.raw_dir,
        block_filter=args.block,
    )

    total_bytes = sum(rec.size_bytes for rec in records)
    print(f"Processed {len(records)} files ({total_bytes / 1_048_576:.2f} MiB):")
    for rec in records:
        print(
            f"  [{rec.status:10s}] {rec.block}/{rec.filename} | "
            f"{rec.size_bytes} B ({rec.size_bytes / 1_048_576:.2f} MiB) | "
            f"sha256={rec.sha256}"
        )


if __name__ == "__main__":
    main()
