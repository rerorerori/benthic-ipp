"""Offline unit tests for SeafloorCharacter label decoding and VAT validation (T1.5)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyogrio.raw
import pytest

from benthic.common import load_config
from benthic.data.labels import (
    decode_label_array,
    decode_label_raster,
    disk_to_memory_labels,
    verify_vat_dbf,
)


def _write_vat_dbf(path: Path, values: list[int], substrates: list[int]) -> Path:
    """Create a standalone ESRI .dbf VAT table using pyogrio (no geopandas)."""
    pyogrio.raw.write(
        str(path),
        geometry=None,
        field_data=[
            np.asarray(values, dtype=np.int32),
            np.asarray(substrates, dtype=np.int32),
        ],
        fields=["VALUE", "SUBSTRATE"],
        driver="ESRI Shapefile",
    )
    return path


def test_t1_5_label_decoding_and_vat_check(
    tmp_path: Path,
    write_synthetic_geotiff: Callable[..., Path],
    sample_label_map_path: Path,
) -> None:
    """T1.5: VALUE % 10 decoding, VAT check, unmapped -> 255, disk 255 -> -1."""
    # Hand-derived mapping from sample_label_map_path:
    #   VALUE 1  -> %10 = 1 -> class 0
    #   VALUE 12 -> %10 = 2 -> class 1
    #   VALUE 23 -> %10 = 3 -> class 2
    #   VALUE 14 -> %10 = 4 -> class 1 (code 4 maps to class 1)
    #   VALUE 15 -> %10 = 5 -> unmapped -> 255
    #   VALUE 0  -> nodata_values -> 255
    #   VALUE 255 -> nodata -> 255
    #   VALUE 63 -> %10 = 3 -> class 2
    raw = np.array(
        [
            [1, 12, 23, 14],
            [15, 0, 255, 63],
        ],
        dtype=np.uint8,
    )
    expected_disk = np.array(
        [
            [0, 1, 2, 1],
            [255, 255, 255, 2],
        ],
        dtype=np.uint8,
    )
    expected_mem = np.array(
        [
            [0, 1, 2, 1],
            [-1, -1, -1, 2],
        ],
        dtype=np.int64,
    )

    tif_path = write_synthetic_geotiff(
        tmp_path / "sc.tif",
        raw,
        origin=(500000.0, 4140004.0),
        res_m=2.0,
        nodata=255,
    )
    vat_path = _write_vat_dbf(
        tmp_path / "sc.tif.vat.dbf",
        values=[1, 12, 23, 14, 15, 63],
        substrates=[1, 2, 3, 4, 5, 3],
    )

    # Pure array check
    label_map = load_config(sample_label_map_path)
    decoded_arr = decode_label_array(raw, label_map, raw_nodata=255)
    np.testing.assert_array_equal(decoded_arr, expected_disk)
    np.testing.assert_array_equal(disk_to_memory_labels(decoded_arr), expected_mem)

    # Full raster + VAT check
    decoded_disk, profile, vat_rows = decode_label_raster(
        tif_path,
        sample_label_map_path,
        vat_path=vat_path,
    )
    assert len(vat_rows) == 6
    assert profile["dtype"] == "uint8"
    assert profile["nodata"] == 255
    np.testing.assert_array_equal(decoded_disk, expected_disk)


def test_t1_5_vat_mismatch_raises(tmp_path: Path) -> None:
    """T1.5b: VAT row where VALUE % 10 != SUBSTRATE raises ValueError."""
    bad_vat = _write_vat_dbf(
        tmp_path / "bad.tif.vat.dbf",
        values=[1, 12, 23],
        substrates=[1, 3, 3],  # 12 % 10 == 2 != 3
    )
    with pytest.raises(ValueError, match="VAT mismatch"):
        verify_vat_dbf(bad_vat)


def test_video_observations_and_habitat_inventory_offline(
    tmp_path: Path,
    sample_label_map_path: Path,
) -> None:
    """Synthetic offline test for video_obs clipping/confusion matrix and habitat DBF inventory."""
    import shapely
    from pyproj import Transformer
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    from benthic.data.align import TargetGrid
    from benthic.data.habitat import inspect_habitat_dbf
    from benthic.data.video import process_video_observations

    # 2x2 grid at 5 m in EPSG:32610: x in [500000, 500010], y in [4140000, 4140010]
    grid = TargetGrid(
        crs=CRS.from_epsg(32610),
        res_m=5.0,
        bounds=(500000.0, 4140000.0, 500010.0, 4140010.0),
        width=2,
        height=2,
        transform=from_origin(500000.0, 4140010.0, 5.0, 5.0),
    )
    label_arr = np.array([[0, 1], [2, 255]], dtype=np.uint8)
    valid_arr = np.array([[1, 1], [1, 0]], dtype=np.uint8)

    # Convert 4 points (3 inside, 1 outside) from EPSG:32610 to WGS84 lon/lat
    to_wgs = Transformer.from_crs("EPSG:32610", "EPSG:4326", always_xy=True)
    pts_utm = [
        (500002.5, 4140007.5),  # (row=0, col=0) -> sc=0; Sand -> vc=0 (match)
        (500007.5, 4140007.5),  # (row=0, col=1) -> sc=1; Rock -> vc=2 (mismatch)
        (500002.5, 4140002.5),  # (row=1, col=0) -> sc=2; Unknown -> vc=-1 (unmapped)
        (500050.0, 4140050.0),  # outside block bounds -> clipped out
    ]
    wkb_pts = np.array(
        [shapely.to_wkb(shapely.Point(*to_wgs.transform(x, y))) for x, y in pts_utm],
        dtype=object,
    )
    shp_path = tmp_path / "video.shp"
    pyogrio.raw.write(
        str(shp_path),
        geometry=wkb_pts,
        field_data=[np.array(["sand", "Rock", "shell hash", "mud"], dtype=object)],
        fields=["MAJOR_GEO"],
        crs="EPSG:4326",
        geometry_type="Point",
        driver="ESRI Shapefile",
    )

    label_map = load_config(sample_label_map_path)
    df, summary = process_video_observations(
        shp_path=shp_path,
        grid=grid,
        label_array=label_arr,
        valid_array=valid_arr,
        label_map=label_map,
        out_csv_path=tmp_path / "video_obs.csv",
    )
    assert len(df) == 3
    assert summary["points_in_block_bounds"] == 3
    assert summary["unmapped_major_geo_in_block"] == {"shell hash": 1}
    assert summary["confusion_matrix"] == [[1, 0, 0], [0, 0, 0], [0, 1, 0]]
    assert summary["overall_agreement_pct"] == 50.0

    # Habitat DBF inventory test
    hab_dbf = tmp_path / "hab.dbf"
    pyogrio.raw.write(
        str(hab_dbf),
        geometry=None,
        field_data=[
            np.array(["Hard", "Soft", "Hard"], dtype=object),
            np.array(["Shelf", "Shelf", "Slope"], dtype=object),
            np.array(["Rock", "Sand", "Rock"], dtype=object),
        ],
        fields=["Ind", "Hab_Type", "Sed"],
        driver="ESRI Shapefile",
    )
    inv = inspect_habitat_dbf(hab_dbf)
    assert inv["num_records"] == 3
    assert inv["fields"] == ["Ind", "Hab_Type", "Sed"]
    assert inv["target_fields"]["Ind"]["value_counts"] == {"Hard": 2, "Soft": 1}
