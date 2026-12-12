"""Experiment output directory creation and config snapshotting."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RESULTS_ROOT = Path("results")
CONFIG_FILENAME = "config.yaml"


def results_dir(
    exp_name: str,
    seed: int,
    config: Mapping[str, Any] | None = None,
    base_dir: str | Path = DEFAULT_RESULTS_ROOT,
) -> Path:
    """Create and return ``<base_dir>/<exp_name>/<seed>/`` and optionally save ``config``.

    Args:
        exp_name: Experiment identifier (non-empty directory name).
        seed: Random seed integer for this run.
        config: Optional configuration mapping to persist as ``config.yaml``.
        base_dir: Root directory for results (defaults to ``results``).

    Returns:
        Path to the created run directory.
    """
    if not exp_name or not exp_name.strip():
        raise ValueError("exp_name must be a non-empty string.")

    out_dir = Path(base_dir) / exp_name / str(int(seed))
    out_dir.mkdir(parents=True, exist_ok=True)

    if config is not None:
        config_copy_path = out_dir / CONFIG_FILENAME
        with config_copy_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(dict(config), fh, sort_keys=False, allow_unicode=True)

    return out_dir
