"""Analytical unit tests for M2a handcrafted terrain and backscatter features (T2.1-T2.4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from benthic.features.backscatter import compute_backscatter_features
from benthic.features.stack import build_and_write_block_features, build_feature_stack
from benthic.features.terrain import (
    compute_bpi,
    compute_curvatures,
    compute_horn_slope_aspect,
    compute_vrm,
    make_disk_footprint,
)

ANALYTICAL_ATOL: float = 1e-6


def _tilted_plane(
    height: int,
    width: int,
    cell_m: float,
    slope_x: float,
    slope_y: float,
    z0: float = -20.0,
) -> np.ndarray:
    """Create north-up plane ``z(r, c) = z0 + slope_x * x + slope_y * y``.

    Here ``x = c * cell_m`` increases East (right) and ``y = -r * cell_m`` increases
    North (up), matching standard north-up GeoTIFF coordinates (``transform.e < 0``).
    """
    rows = np.arange(height, dtype=np.float64)[:, None]
    cols = np.arange(width, dtype=np.float64)[None, :]
    x = cols * cell_m
    y = -rows * cell_m
    return z0 + slope_x * x + slope_y * y


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (0.15, -0.25),
        (-0.30, 0.10),
        (0.0, -0.40),
        (0.20, 0.0),
    ],
)
def test_t2_1_tilted_plane_analytical(a: float, b: float) -> None:
    """T2.1: Tilted plane z = a*x + b*y matches exact slope, aspect, curv=0, BPI=0, VRM=0."""
    cell_m = 5.0
    h, w = 35, 35
    bathy = _tilted_plane(h, w, cell_m=cell_m, slope_x=a, slope_y=b)
    bs = np.full((h, w), 1.5, dtype=np.float64)
    valid = np.ones((h, w), dtype=bool)

    stack = build_feature_stack(
        bathy=bathy,
        backscatter=bs,
        valid=valid,
        cell_m=cell_m,
        radii_px=(3, 9),
        bpi_inner_radii_px=(1, 3),
    )
    band = {name: stack.data[i] for i, name in enumerate(stack.band_names)}

    # Interior pixels at distance >= 10 cells from border (outside r=9 + 1-px Horn rim)
    sl = (slice(10, h - 10), slice(10, w - 10))
    assert np.all(stack.feat_valid[sl])

    grad_norm = float(np.hypot(a, b))
    expected_slope_deg = float(np.degrees(np.arctan(grad_norm)))
    expected_aspect_sin = -a / grad_norm
    expected_aspect_cos = -b / grad_norm

    np.testing.assert_allclose(band["slope_deg"][sl], expected_slope_deg, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(band["aspect_sin"][sl], expected_aspect_sin, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(band["aspect_cos"][sl], expected_aspect_cos, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(band["curv_plan"][sl], 0.0, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(band["curv_profile"][sl], 0.0, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(band["bpi_r3"][sl], 0.0, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(band["bpi_r9"][sl], 0.0, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(band["vrm_r3"][sl], 0.0, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(band["vrm_r9"][sl], 0.0, atol=ANALYTICAL_ATOL)


def test_flat_plane_zero_aspect_and_curvature() -> None:
    """Flat horizontal plane produces slope=0, aspect_sin=0, aspect_cos=0, curv=0, VRM=0."""
    h, w = 25, 25
    bathy = np.full((h, w), -30.0, dtype=np.float64)
    valid = np.ones((h, w), dtype=bool)

    slope_deg, a_sin, a_cos, s_rad = compute_horn_slope_aspect(bathy, valid, cell_m=5.0)
    c_plan, c_prof = compute_curvatures(bathy, valid, cell_m=5.0)
    vrm = compute_vrm(s_rad, a_sin, a_cos, valid, radius_px=3)

    sl = (slice(5, h - 5), slice(5, w - 5))
    np.testing.assert_allclose(slope_deg[sl], 0.0, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(a_sin[sl], 0.0, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(a_cos[sl], 0.0, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(c_plan[sl], 0.0, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(c_prof[sl], 0.0, atol=ANALYTICAL_ATOL)
    np.testing.assert_allclose(vrm[sl], 0.0, atol=ANALYTICAL_ATOL)


def test_t2_2_single_pit_bpi() -> None:
    """T2.2: Single pit on flat seabed gives BPI = -depth_drop < 0 at center and 0 outside ring."""
    h, w = 31, 31
    pit_r, pit_c = 15, 15
    pit_drop = 8.0
    bathy = np.full((h, w), -20.0, dtype=np.float64)
    bathy[pit_r, pit_c] = -20.0 - pit_drop
    valid = np.ones((h, w), dtype=bool)

    bpi_r3 = compute_bpi(bathy, valid, inner_radius_px=1, outer_radius_px=3)
    bpi_r9 = compute_bpi(bathy, valid, inner_radius_px=3, outer_radius_px=9)

    # At pit center: annulus excludes (0, 0), so annulus mean == -20.0 -> BPI == -8.0 exactly
    assert bpi_r3[pit_r, pit_c] == pytest.approx(-pit_drop, abs=ANALYTICAL_ATOL)
    assert bpi_r9[pit_r, pit_c] == pytest.approx(-pit_drop, abs=ANALYTICAL_ATOL)
    assert bpi_r3[pit_r, pit_c] < 0.0

    # Surrounding cells strictly beyond outer_radius_px have exact BPI == 0.0
    assert bpi_r3[pit_r, pit_c + 4] == pytest.approx(0.0, abs=ANALYTICAL_ATOL)
    assert bpi_r3[pit_r - 5, pit_c] == pytest.approx(0.0, abs=ANALYTICAL_ATOL)
    assert bpi_r9[pit_r, pit_c + 10] == pytest.approx(0.0, abs=ANALYTICAL_ATOL)


def test_t2_3_constant_backscatter() -> None:
    """T2.3: Constant backscatter field yields std = 0 and mean = median = constant value."""
    h, w = 31, 31
    const_val = 1234.5
    bs = np.full((h, w), const_val, dtype=np.float64)
    valid = np.ones((h, w), dtype=bool)

    feats = compute_backscatter_features(bs, valid, radii_px=(3, 9))
    sl = (slice(10, h - 10), slice(10, w - 10))
    for r in (3, 9):
        np.testing.assert_allclose(feats[f"bs_mean_r{r}"][sl], const_val, atol=ANALYTICAL_ATOL)
        np.testing.assert_allclose(feats[f"bs_median_r{r}"][sl], const_val, atol=ANALYTICAL_ATOL)
        np.testing.assert_allclose(feats[f"bs_std_r{r}"][sl], 0.0, atol=ANALYTICAL_ATOL)


def test_t2_4_nan_valid_threshold_and_border_median_exactness() -> None:
    """T2.4: Windows with valid fraction < 0.50 produce NaN; >= 0.50 matches exact nanmedian."""
    # Disk r=3 has 29 cells; 50% threshold is 14.5 -> <=14 valid is NaN, >=15 valid is finite.
    disk3 = make_disk_footprint(3)
    assert int(np.sum(disk3)) == 29

    h, w = 15, 15
    center_r, center_c = 7, 7
    rng = np.random.default_rng(123)
    bs = rng.normal(loc=2.0, scale=1.5, size=(h, w))
    bathy = _tilted_plane(h, w, cell_m=5.0, slope_x=0.1, slope_y=-0.2)

    dr, dc = np.nonzero(disk3)
    abs_r = center_r + dr - 3
    abs_c = center_c + dc - 3

    # Case A: Exactly 14 valid cells in r=3 disk around center (14/29 = 48.3% < 50%) -> NaN
    valid_14 = np.zeros((h, w), dtype=bool)
    valid_14[center_r, center_c] = True
    # Add 13 more cells inside disk (excluding center)
    non_center = [(int(r), int(c)) for r, c in zip(abs_r, abs_c, strict=True) if (r, c) != (7, 7)]
    for r, c in non_center[:13]:
        valid_14[r, c] = True
    assert int(np.sum(valid_14[abs_r, abs_c])) == 14

    bs_f14 = compute_backscatter_features(bs, valid_14, radii_px=(3,), min_valid_frac=0.5)
    assert np.isnan(bs_f14["bs_mean_r3"][center_r, center_c])
    assert np.isnan(bs_f14["bs_std_r3"][center_r, center_c])
    assert np.isnan(bs_f14["bs_median_r3"][center_r, center_c])

    # Case B: Exactly 15 valid cells in r=3 disk around center (15/29 = 51.7% >= 50%) -> exact
    valid_15 = valid_14.copy()
    r15, c15 = non_center[13]
    valid_15[r15, c15] = True
    assert int(np.sum(valid_15[abs_r, abs_c])) == 15

    bs_f15 = compute_backscatter_features(bs, valid_15, radii_px=(3,), min_valid_frac=0.5)
    disk_vals = bs[abs_r, abs_c][valid_15[abs_r, abs_c]]
    assert bs_f15["bs_mean_r3"][center_r, center_c] == pytest.approx(
        float(np.mean(disk_vals)), abs=ANALYTICAL_ATOL
    )
    assert bs_f15["bs_std_r3"][center_r, center_c] == pytest.approx(
        float(np.std(disk_vals)), abs=ANALYTICAL_ATOL
    )
    assert bs_f15["bs_median_r3"][center_r, center_c] == pytest.approx(
        float(np.median(disk_vals)), abs=ANALYTICAL_ATOL
    )

    # Full stack feat_valid is False wherever any band is NaN
    stack14 = build_feature_stack(
        bathy, bs, valid_14, cell_m=5.0, radii_px=(3,), bpi_inner_radii_px=(1,)
    )
    assert not stack14.feat_valid[center_r, center_c]


def test_block_geotiff_roundtrip(tmp_path: Path) -> None:
    """build_and_write_block_features writes matching features.tif, feat_valid.tif, and meta."""
    h, w = 24, 24
    cell_m = 5.0
    bathy = _tilted_plane(h, w, cell_m=cell_m, slope_x=0.1, slope_y=0.05).astype(np.float32)
    bs = np.full((h, w), -0.5, dtype=np.float32)
    valid = np.ones((h, w), dtype=np.uint8)
    valid[:2, :] = 0

    transform = from_origin(500000.0, 4150000.0, cell_m, cell_m)
    common_profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "crs": "EPSG:32610",
        "transform": transform,
    }
    with rasterio.open(
        tmp_path / "bathy.tif", "w", dtype="float32", nodata=np.nan, **common_profile
    ) as dst:
        dst.write(bathy, 1)
    with rasterio.open(
        tmp_path / "bs.tif", "w", dtype="float32", nodata=np.nan, **common_profile
    ) as dst:
        dst.write(bs, 1)
    with rasterio.open(
        tmp_path / "valid.tif", "w", dtype="uint8", nodata=0, **common_profile
    ) as dst:
        dst.write(valid, 1)

    meta = build_and_write_block_features(tmp_path, radii_px=(3, 9), bpi_inner_radii_px=(1, 3))
    assert meta["n_bands"] == 17
    assert (tmp_path / "features.tif").exists()
    assert (tmp_path / "feat_valid.tif").exists()
    assert (tmp_path / "features_meta.json").exists()

    with rasterio.open(tmp_path / "features.tif") as ds:
        assert ds.count == meta["n_bands"]
        assert list(ds.descriptions) == meta["band_names"]
        arr = ds.read()
    with rasterio.open(tmp_path / "feat_valid.tif") as ds_v:
        fv = ds_v.read(1) == 1

    assert int(np.sum(fv)) == meta["feat_valid_pixels"]
    assert np.all(np.isfinite(arr[:, fv]))
    assert not np.any(fv[:2, :])
