"""Shared pytest fixtures for benthic-ipp unit tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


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


@pytest.fixture()
def write_synthetic_geotiff() -> Callable[..., Path]:
    """Factory fixture to write a single-band synthetic GeoTIFF with rasterio."""

    def _writer(
        path: Path,
        data: np.ndarray,
        origin: tuple[float, float],
        res_m: float,
        crs: str = "EPSG:32610",
        nodata: Any = None,
    ) -> Path:
        arr = np.asarray(data)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}.")
        transform = from_origin(origin[0], origin[1], res_m, res_m)
        profile = {
            "driver": "GTiff",
            "height": arr.shape[0],
            "width": arr.shape[1],
            "count": 1,
            "dtype": arr.dtype,
            "crs": crs,
            "transform": transform,
            "nodata": nodata,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(arr, 1)
        return path

    return _writer


@pytest.fixture()
def sample_label_map_path(tmp_path: Path) -> Path:
    """Write a minimal label_map YAML matching configs/label_map.yaml schema v2."""
    p = tmp_path / "label_map.yaml"
    p.write_text(
        "schema_version: 2\n"
        "ignore_index: -1\n"
        "label_file:\n"
        "  dtype: uint8\n"
        "  nodata: 255\n"
        "raw_decoding:\n"
        "  method: mod10_with_vat_check\n"
        "  nodata_values: [0, 255]\n"
        "substrate_to_class:\n"
        "  1: 0\n"
        "  2: 1\n"
        "  3: 2\n"
        "  4: 1\n"
        "video_major_geo_to_class:\n"
        "  Mud: 0\n"
        "  Sand: 0\n"
        "  Gravel: 1\n"
        "  Cobble: 1\n"
        "  Boulder: 2\n"
        "  Rock: 2\n",
        encoding="utf-8",
    )
    return p
