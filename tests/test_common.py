"""Unit tests for benthic.common (config, seed, io)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from benthic.common import (
    CONFIG_FILENAME,
    add_config_args,
    apply_overrides,
    load_config,
    make_torch_generator,
    results_dir,
    seed_everything,
)


def test_load_config(sample_config_path: Path) -> None:
    """YAML config loads into expected nested Python types."""
    cfg = load_config(sample_config_path)
    assert cfg["exp_name"] == "demo"
    assert cfg["seed"] == 7
    assert cfg["model"]["lr"] == pytest.approx(0.01)
    assert cfg["model"]["hidden_dim"] == 64
    assert cfg["model"]["use_ard"] is False


def test_load_config_scientific_floats(tmp_path: Path) -> None:
    """Unquoted scientific notation in a YAML file is a float; quoted stays str."""
    path = tmp_path / "sci.yaml"
    path.write_text(
        'model:\n  lr: 1e-3\n  wd: 1.0e-4\n  tag: "1e-3"\n  n: 10\n  v: 1.5\n',
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert isinstance(cfg["model"]["lr"], float)
    assert cfg["model"]["lr"] == pytest.approx(1e-3)
    assert cfg["model"]["wd"] == pytest.approx(1e-4)
    assert cfg["model"]["tag"] == "1e-3"
    assert cfg["model"]["n"] == 10 and isinstance(cfg["model"]["n"], int)
    assert cfg["model"]["v"] == pytest.approx(1.5)


def test_config_set_overrides_types_and_cli(sample_config_path: Path) -> None:
    """--set overrides parse scientific floats, ints, bools, and strings cleanly."""
    parser = add_config_args(argparse.ArgumentParser())
    args = parser.parse_args(
        [
            "--config",
            str(sample_config_path),
            "--set",
            "model.lr=1e-3",
            "--set",
            "model.hidden_dim=128",
            "--set",
            "model.use_ard=true",
            "--set",
            "exp_name=updated",
            "--set",
            "trainer.device=cpu",
        ]
    )

    cfg = load_config(args.config, overrides=args.overrides)
    assert isinstance(cfg["model"]["lr"], float)
    assert cfg["model"]["lr"] == pytest.approx(1e-3)
    assert isinstance(cfg["model"]["hidden_dim"], int)
    assert cfg["model"]["hidden_dim"] == 128
    assert cfg["model"]["use_ard"] is True
    assert cfg["exp_name"] == "updated"
    assert cfg["trainer"]["device"] == "cpu"

    # apply_overrides must not mutate input dict
    base = {"model": {"lr": 0.01}}
    overridden = apply_overrides(base, ["model.lr=1e-3"])
    assert base["model"]["lr"] == pytest.approx(0.01)
    assert overridden["model"]["lr"] == pytest.approx(1e-3)


def test_config_override_invalid_raises() -> None:
    """Malformed overrides or non-mapping traversal raise ValueError."""
    base = {"model": 123}
    with pytest.raises(ValueError, match="expected 'key.path=value'"):
        apply_overrides(base, ["model.lr"])
    with pytest.raises(ValueError, match="Invalid override key path"):
        apply_overrides(base, ["model..lr=0.1"])
    with pytest.raises(ValueError, match="non-mapping"):
        apply_overrides(base, ["model.lr=0.1"])


def test_results_dir_creates_path_and_copies_config(
    sample_config_path: Path,
    tmp_path: Path,
) -> None:
    """results_dir creates <base>/<exp>/<seed>/ and writes a config.yaml copy."""
    cfg = load_config(sample_config_path, overrides=["model.lr=1e-3"])
    out = results_dir("habitat_gp", seed=42, config=cfg, base_dir=tmp_path)

    assert out == tmp_path / "habitat_gp" / "42"
    assert out.is_dir()

    saved_path = out / CONFIG_FILENAME
    assert saved_path.is_file()
    reloaded = load_config(saved_path)
    assert reloaded == cfg


def test_seed_everything_and_torch_generator_reproducible() -> None:
    """seed_everything and make_torch_generator produce deterministic draws."""
    seed_everything(123)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5)
    th_a = torch.rand(5)

    seed_everything(123)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5)
    th_b = torch.rand(5)

    assert py_a == py_b
    np.testing.assert_array_equal(np_a, np_b)
    assert torch.equal(th_a, th_b)

    g1 = make_torch_generator(7)
    g2 = make_torch_generator(7)
    assert torch.equal(torch.rand(8, generator=g1), torch.rand(8, generator=g2))
