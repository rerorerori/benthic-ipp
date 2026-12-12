"""YAML configuration loading and CLI `--set key.subkey=value` overrides."""

from __future__ import annotations

import argparse
import copy
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

# PyYAML implements YAML 1.1, which treats scientific notation without a decimal
# point (e.g. "1e-3") as a string. Match unquoted scientific-notation floats explicitly.
_SCI_FLOAT_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]?\d+$")


def parse_override_value(raw: str) -> Any:
    """Parse a CLI override value string into a Python scalar/container via YAML.

    Handles int, float (including scientific notation like ``1e-3``), bool, None,
    str, and inline YAML lists/dicts.
    """
    value = yaml.safe_load(raw)
    stripped = raw.strip()
    is_quoted = (
        len(stripped) >= 2
        and stripped[0] == stripped[-1]
        and stripped[0] in ("'", '"')
    )
    if isinstance(value, str) and not is_quoted and _SCI_FLOAT_RE.match(stripped):
        return float(stripped)
    return value


def apply_overrides(
    config: dict[str, Any],
    overrides: Sequence[str],
) -> dict[str, Any]:
    """Return a deep copy of ``config`` with ``a.b=val`` overrides applied."""
    updated: dict[str, Any] = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(
                f"Invalid override {item!r}: expected 'key.path=value' format."
            )
        key_path, raw_value = item.split("=", 1)
        keys = [k.strip() for k in key_path.split(".")]
        if not keys or any(not k for k in keys):
            raise ValueError(f"Invalid override key path in {item!r}.")

        cursor: dict[str, Any] = updated
        for key in keys[:-1]:
            existing = cursor.get(key)
            if existing is None:
                cursor[key] = {}
                cursor = cursor[key]
            elif isinstance(existing, dict):
                cursor = existing
            else:
                raise ValueError(
                    f"Cannot traverse into non-mapping key {key!r} while setting {key_path!r}."
                )
        cursor[keys[-1]] = parse_override_value(raw_value)
    return updated


def load_config(
    path: str | Path,
    overrides: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load a YAML configuration file and optionally apply ``--set`` overrides."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)

    if loaded is None:
        config: dict[str, Any] = {}
    elif isinstance(loaded, dict):
        config = loaded
    else:
        raise ValueError(
            f"Config file {config_path} must contain a YAML mapping at top level, "
            f"got {type(loaded).__name__}."
        )

    if overrides:
        return apply_overrides(config, overrides)
    return config


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register ``--config`` and repeatable ``--set key=val`` options on ``parser``."""
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML experiment configuration file.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config entry using dot notation (e.g. --set model.lr=1e-3).",
    )
    return parser
