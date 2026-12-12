"""Offline unit tests for alignment, mode resampling, and backscatter mosaic (T1.1, T1.2, T1.7)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from rasterio.enums import Resampling

from benthic.data.align import (
    compute_target_grid,
    reproject_to_grid,
)
from benthic.data.mosaic import build_backscatter_mosaic


def test_t1_1_alignment_shift_and_2m_to_5m_average(
    tmp_path: Path,
    write_synthetic_geotiff: Callable[..., Path],
) -> None:
    """T1.1: Shifted 2 m GeoTIFFs aligned to 5 m grid match hand-calculated average (tol 1e-6).

    Analytical derivation:
      - Bathy covers x in [500000, 500040], y in [4140000, 4140040] (20x20 at 2 m).
      - Label covers x in [500010, 500050], y in [4140010, 4140050] (20x20 at 2 m, shifted +10 m).
      - Intersection is x in [500010, 500040], y in [4140010, 4140040] -> 6x6 pixels at 5 m.
      - Every 10 m block of 5 native 2 m columns in bathy repeats [10, 10, 20, 30, 30]:
          * First 5 m pixel [0, 5] overlaps cols 0,1 (4 m of 10) and half of col 2 (1 m of 20):
              average = (4 * 10 + 1 * 20) / 5 = 12.0
          * Second 5 m pixel [5, 10] overlaps half of col 2 (1 m of 20) and cols 3,4 (4 m of 30):
              average = (1 * 20 + 4 * 30) / 5 = 28.0
      - Because the intersection starts at +10 m (exact multiple of 10 m), the 6 target columns
        must analytically equal [12.0, 28.0, 12.0, 28.0, 12.0, 28.0] on every row.
    """
    row_pattern = np.tile(np.array([10.0, 10.0, 20.0, 30.0, 30.0], dtype=np.float32), 4)
    bathy_2m = np.tile(row_pattern, (20, 1))
    label_2m = np.zeros((20, 20), dtype=np.uint8)

    bathy_path = write_synthetic_geotiff(
        tmp_path / "bathy_2m.tif",
        bathy_2m,
        origin=(500000.0, 4140040.0),
        res_m=2.0,
        nodata=-9999.0,
    )
    label_path = write_synthetic_geotiff(
        tmp_path / "label_2m.tif",
        label_2m,
        origin=(500010.0, 4140050.0),
        res_m=2.0,
        nodata=255,
    )

    grid = compute_target_grid([bathy_path, label_path], target_crs="EPSG:32610", res_m=5.0)
    assert grid.bounds == (500010.0, 4140010.0, 500040.0, 4140040.0)
    assert (grid.height, grid.width) == (6, 6)

    aligned_bathy = reproject_to_grid(
        bathy_path,
        grid,
        resampling=Resampling.average,
        dst_dtype=np.float32,
        dst_nodata=np.nan,
    )
    expected = np.tile(np.array([12.0, 28.0, 12.0, 28.0, 12.0, 28.0], dtype=np.float32), (6, 1))
    np.testing.assert_allclose(aligned_bathy, expected, atol=1e-6, rtol=0.0)


def test_t1_2_label_mode_resampling_no_new_classes_and_majority(
    tmp_path: Path,
    write_synthetic_geotiff: Callable[..., Path],
) -> None:
    """T1.2: Mode resampling creates no new classes and picks majority in 5x5 pattern.

    Construct a 5x5 native 1 m pattern (covering one 5 m target cell) and a second
    5x5 block next to it (10x5 total -> 2x1 target cells at 5 m):
      - Left 5x5 block: 17 pixels of class 2, 8 pixels of class 0 -> mode = 2
      - Right 5x5 block: 18 pixels of class 0, 7 pixels of class 2 -> mode = 0
      - Class 1 is completely absent from input; mode resampling must never synthesize class 1.
    """
    left_block = np.full((5, 5), 2, dtype=np.uint8)
    left_block[0, :] = 0
    left_block[1, :3] = 0  # 8 zeros, 17 twos -> majority 2

    right_block = np.zeros((5, 5), dtype=np.uint8)
    right_block[0, :] = 2
    right_block[1, :2] = 2  # 7 twos, 18 zeros -> majority 0

    label_1m = np.hstack([left_block, right_block])
    src_path = write_synthetic_geotiff(
        tmp_path / "decoded_1m.tif",
        label_1m,
        origin=(500000.0, 4140005.0),
        res_m=1.0,
        nodata=255,
    )

    grid = compute_target_grid([src_path], target_crs="EPSG:32610", res_m=5.0)
    assert (grid.height, grid.width) == (1, 2)

    aligned = reproject_to_grid(
        src_path,
        grid,
        resampling=Resampling.mode,
        dst_dtype=np.uint8,
        dst_nodata=255,
    )
    assert set(np.unique(aligned).tolist()).issubset({0, 2, 255})
    np.testing.assert_array_equal(aligned, np.array([[2, 0]], dtype=np.uint8))


def test_t1_7_backscatter_mosaic_priority_source_and_robust_norm(
    tmp_path: Path,
    write_synthetic_geotiff: Callable[..., Path],
) -> None:
    """T1.7: Priority by valid coverage, bs_source tracking, and median=0 / IQR=1 per sensor."""
    # Grid: 4 rows x 5 cols at 5 m (20 pixels total)
    # Sensor A (passed second in list to verify sorting by coverage, NOT input order!):
    #   valid on rows 0..2 (15 pixels), nodata=0 on row 3.
    #   values: [100, 110, 120, 130, 140] repeated -> median=120, q25=110, q75=130, IQR=20
    # Sensor B (passed first in list):
    #   valid on rows 2..3 (10 pixels), nodata=0 on rows 0..1.
    #   values: [10, 20, 30, 40, 50] repeated -> median=30, q25=20, q75=40, IQR=20
    # Note: Row 2 is overlap -> Sensor A (15 > 10 valid px) MUST take priority (bs_source = 0).
    # Row 3 is Sensor B only -> filled by Sensor B (bs_source = 1).
    sensor_a = np.zeros((4, 5), dtype=np.uint8)
    sensor_a[:3, :] = np.array([100, 110, 120, 130, 140], dtype=np.uint8)

    sensor_b = np.zeros((4, 5), dtype=np.uint8)
    sensor_b[2:, :] = np.array([10, 20, 30, 40, 50], dtype=np.uint8)
    # Leave bottom-right pixel nodata in BOTH sensors to test nodata propagation
    sensor_b[3, 4] = 0

    path_a = write_synthetic_geotiff(
        tmp_path / "bs_a.tif",
        sensor_a,
        origin=(500000.0, 4140020.0),
        res_m=5.0,
        nodata=0,
    )
    path_b = write_synthetic_geotiff(
        tmp_path / "bs_b.tif",
        sensor_b,
        origin=(500000.0, 4140020.0),
        res_m=5.0,
        nodata=0,
    )

    grid = compute_target_grid([path_a], target_crs="EPSG:32610", res_m=5.0)
    result = build_backscatter_mosaic(
        sensor_entries=[
            {"path": path_b, "sensor": "SensorB", "filename": "bs_b.tif"},
            {"path": path_a, "sensor": "SensorA", "filename": "bs_a.tif"},
        ],
        grid=grid,
    )

    # Priority order: SensorA (15 px) -> index 0; SensorB (9 px) -> index 1
    assert [s["sensor"] for s in result.norm_params] == ["SensorA", "SensorB"]
    assert result.norm_params[0]["priority_index"] == 0
    assert result.norm_params[1]["priority_index"] == 1

    # Check per-sensor normalized arrays have median == 0 and IQR == 1
    for norm_arr in result.normalized_layers:
        valid_vals = norm_arr[np.isfinite(norm_arr)]
        assert float(np.median(valid_vals)) == pytest.approx(0.0, abs=1e-6)
        q25, q75 = np.percentile(valid_vals, [25.0, 75.0])
        assert float(q75 - q25) == pytest.approx(1.0, abs=1e-6)

    # Check bs_source map
    expected_source = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],  # overlap row goes to SensorA (0)
            [1, 1, 1, 1, 255],  # gap row goes to SensorB (1), except (3,4) nodata (255)
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(result.bs_source, expected_source)

    # Analytical check on row 0 (SensorA: median=120, IQR=20)
    np.testing.assert_allclose(
        result.mosaic[0, :],
        np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32),
        atol=1e-6,
    )
    assert np.isnan(result.mosaic[3, 4])
