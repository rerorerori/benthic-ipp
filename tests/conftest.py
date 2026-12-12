"""Shared pytest fixtures for benthic-ipp unit tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture()
def sample_config_path(tmp_path: Path) -> Path:
    """Write a small nested YAML config file in a temporary directory."""
    cfg_file = tmp_path / "exp.yaml"
    cfg_file.write_text(
        "exp_name: demo\n"
        "seed: 7\n"
        "model:\n"
        "  lr: 0.01\n"
        "  hidden_dim: 64\n"
        "  use_ard: false\n",
        encoding="utf-8",
    )
    return cfg_file
