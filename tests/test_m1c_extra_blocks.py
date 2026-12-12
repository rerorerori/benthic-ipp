"""Tests for M1c extra USGS CSMP blocks (T1c.1 - T1c.4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.enums import Resampling

from benthic.common import load_config
from benthic.data.align import TargetGrid, reproject_to_grid
from benthic.data.labels import DISK_NODATA, decode_label_array, decode_label_raster
from benthic.data.tiles import generate_tiles

MANIFEST_PATH = Path("configs/data_manifest.yaml")
LABEL_MAP_PATH = Path("configs/label_map.yaml")
EXTRA_BLOCKS: tuple[str, ...] = ("offshore_pigeon_point", "offshore_santa_cruz")
EXISTING_BLOCKS: tuple[str, ...] = ("offshore_half_moon_bay", "offshore_bodega_head")

# Immutable reference snapshot of existing M1b blocks (byte counts & URLs must never drift).
EXISTING_REFERENCE: dict[str, dict[str, Any]] = {
    "offshore_half_moon_bay": {
        "role": "dev",
        "files": [
            (
                "https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data/Bathymetry_OffshoreHalfMoonBay.zip",
                117417285,
            ),
            (
                "https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data/BackscatterA_8101_OffshoreHalfMoonBay.zip",
                11249794,
            ),
            (
                "https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data/BackscatterB_7125_OffshoreHalfMoonBay.zip",
                25032372,
            ),
            (
                "https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data/SeafloorCharacter_OffshoreHalfMoonBay.zip",
                3393850,
            ),
            (
                "https://pubs.usgs.gov/ds/781/OffshoreHalfMoonBay/data/Habitat_OffshoreHalfMoonBay.zip",
                2815790,
            ),
            (
                "https://pubs.usgs.gov/ds/781/video_observations/data/f307nc_video_observations.zip",
                259539,
            ),
        ],
    },
    "offshore_bodega_head": {
        "role": "test",
        "files": [
            (
                "https://pubs.usgs.gov/ds/781/OffshoreBodegaHead/data/Bathymetry_OffshoreBodegaHead.zip",
                50548187,
            ),
            (
                "https://pubs.usgs.gov/ds/781/OffshoreBodegaHead/data/BackscatterA_8101_OffshoreBodegaHead.zip",
                43753173,
            ),
            (
                "https://pubs.usgs.gov/ds/781/OffshoreBodegaHead/data/BackscatterB_7125_OffshoreBodegaHead.zip",
                1693442,
            ),
            (
                "https://pubs.usgs.gov/ds/781/OffshoreBodegaHead/data/BackscatterC_Swath_OffshoreBodegaHead.zip",
                11338311,
            ),
            (
                "https://pubs.usgs.gov/ds/781/OffshoreBodegaHead/data/SeafloorCharacter_OffshoreBodegaHead.zip",
                2184077,
            ),
            (
                "https://pubs.usgs.gov/ds/781/OffshoreBodegaHead/data/Habitat_OffshoreBodegaHead.zip",
                627345,
            ),
            (
                "https://pubs.usgs.gov/ds/781/video_observations/data/l908nc_video_observations.zip",
                182145,
            ),
        ],
    },
}

REQUIRED_BLOCK_KEYS: set[str] = {
    "name",
    "display_name",
    "role",
    "publication",
    "citation",
    "catalog_url",
    "native_crs",
    "files",
}
REQUIRED_FILE_KEYS: set[str] = {
    "url",
    "filename",
    "layer",
    "size_mb",
    "content_length_bytes",
    "sha256",
}
REQUIRED_LAYERS: set[str] = {
    "bathy",
    "backscatter",
    "label",
    "habitat_polygons",
    "video_obs",
}


def _resolve_existing_data_root() -> Path | None:
    """Locate read-only data/ root holding existing HMB and Bodega Head blocks."""
    candidates = [Path("data"), Path("../benthic-ipp/data")]
    for root in candidates:
        if all(
            (root / "processed" / b / "label.tif").is_file()
            and (root / "raw" / b / "label").is_dir()
            for b in EXISTING_BLOCKS
        ):
            return root
    return None


def _find_single_tif(root: Path) -> Path:
    matches = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
    )
    assert len(matches) == 1, f"Expected 1 tif under {root}, found {len(matches)}"
    return matches[0]


def test_t1c_1_manifest_schema_urls_and_existing_unchanged() -> None:
    """T1c.1: Manifest extra blocks match schema, URLs are unique, existing blocks unchanged."""
    manifest = load_config(MANIFEST_PATH)
    assert manifest["schema_version"] == 2
    assert manifest["target_grid"]["crs"] == "EPSG:32610"
    assert float(manifest["target_grid"]["res_m"]) == 5.0

    blocks = manifest["blocks"]
    block_by_name = {b["name"]: b for b in blocks}
    assert len(block_by_name) == len(blocks), "Duplicate block names in manifest."

    for bname in (*EXISTING_BLOCKS, *EXTRA_BLOCKS):
        assert bname in block_by_name, f"Missing block {bname!r} in manifest."

    # 1) Existing two blocks unchanged
    for bname, ref in EXISTING_REFERENCE.items():
        blk = block_by_name[bname]
        assert blk["role"] == ref["role"]
        actual_pairs = [(f["url"], int(f["content_length_bytes"])) for f in blk["files"]]
        assert actual_pairs == ref["files"]

    # 2) Schema & URL uniqueness checks across all blocks
    global_non_video_urls: list[str] = []
    for blk in blocks:
        assert REQUIRED_BLOCK_KEYS.issubset(blk.keys())
        if blk["name"] in EXTRA_BLOCKS:
            assert blk["role"] == "extra"

        block_urls: list[str] = []
        layers_present: set[str] = set()
        total_bytes = 0
        for entry in blk["files"]:
            assert REQUIRED_FILE_KEYS.issubset(entry.keys())
            assert entry["url"].startswith("https://")
            assert int(entry["content_length_bytes"]) > 0
            assert float(entry["size_mb"]) > 0.0
            block_urls.append(entry["url"])
            layers_present.add(entry["layer"])
            total_bytes += int(entry["content_length_bytes"])
            if entry["layer"] != "video_obs":
                global_non_video_urls.append(entry["url"])

        # Every URL unique within its block, all 5 core layers present, < 2 GiB per block
        assert len(block_urls) == len(set(block_urls)), f"Duplicate URL in {blk['name']}"
        assert REQUIRED_LAYERS.issubset(layers_present)
        assert total_bytes < 2 * 1024 * 1024 * 1024

    # All raster/habitat URLs globally unique across blocks
    assert len(global_non_video_urls) == len(set(global_non_video_urls))


def test_t1c_2_label_override_and_extra_role_tiles() -> None:
    """T1c.2: block_overrides maps ignored codes to 255 while keeping other codes analytical."""
    label_map = load_config(LABEL_MAP_PATH)
    assert label_map["block_overrides"]["offshore_santa_cruz"]["ignore_substrate"] == [5]

    # Hand-computed analytical expectations on a synthetic VALUE raster:
    #   VALUE % 10: 1 -> 0, 2 -> 1, 3 -> 2, 4 -> 1, 5 -> 255 (ignore), 0/255 -> 255
    raw = np.array(
        [
            [0, 1, 2, 3, 4, 5],
            [11, 12, 13, 14, 15, 55],
            [53, 255, 61, 62, 63, 25],
        ],
        dtype=np.int16,
    )
    expected = np.array(
        [
            [255, 0, 1, 2, 1, 255],
            [0, 1, 2, 1, 255, 255],
            [2, 255, 0, 1, 2, 255],
        ],
        dtype=np.uint8,
    )
    decoded_sc = decode_label_array(raw, label_map=label_map, block_name="offshore_santa_cruz")
    np.testing.assert_array_equal(decoded_sc, expected)

    # Verify block_overrides actively removes a mapped substrate code ONLY for that block
    custom_map = {
        **label_map,
        "block_overrides": {"synthetic_block": {"ignore_substrate": [4, 5]}},
    }
    decoded_override = decode_label_array(raw, label_map=custom_map, block_name="synthetic_block")
    expected_override = expected.copy()
    expected_override[raw % 10 == 4] = DISK_NODATA
    np.testing.assert_array_equal(decoded_override, expected_override)

    # Unlisted block keeps standard mapping (code 4 -> 1)
    decoded_default = decode_label_array(
        raw, label_map=custom_map, block_name="offshore_pigeon_point"
    )
    np.testing.assert_array_equal(decoded_default, expected)

    # role="extra" behaves identically to role="test" in tile generation
    valid_syn = np.ones((48, 48), dtype=np.uint8)
    label_syn = np.zeros((48, 48), dtype=np.uint8)
    df_extra = generate_tiles(valid_syn, label_syn, role="extra", patch_px=16, stride_px=16)
    df_test = generate_tiles(valid_syn, label_syn, role="test", patch_px=16, stride_px=16)
    assert len(df_extra) == len(df_test) > 0
    assert set(df_extra["split"].unique()) == {"test"}
    np.testing.assert_array_equal(df_extra["row"].to_numpy(), df_test["row"].to_numpy())
    np.testing.assert_array_equal(df_extra["col"].to_numpy(), df_test["col"].to_numpy())


@pytest.mark.data
@pytest.mark.parametrize("block_name", EXISTING_BLOCKS)
def test_t1c_3_existing_blocks_label_backward_compat(block_name: str) -> None:
    """T1c.3: Re-decoding HMB and Bodega Head reproduces existing label.tif pixel-for-pixel."""
    data_root = _resolve_existing_data_root()
    if data_root is None:
        pytest.skip("Existing HMB/Bodega Head raw+processed data not found (read-only lookup).")

    existing_label_path = data_root / "processed" / block_name / "label.tif"
    raw_label_tif = _find_single_tif(data_root / "raw" / block_name / "label")

    with rasterio.open(existing_label_path) as ds:
        existing_label = ds.read(1)
        grid = TargetGrid(
            crs=f"EPSG:{ds.crs.to_epsg()}",
            res_m=float(abs(ds.transform.a)),
            bounds=(ds.bounds.left, ds.bounds.bottom, ds.bounds.right, ds.bounds.top),
            width=ds.width,
            height=ds.height,
            transform=ds.transform,
        )

    decoded_2m, decoded_profile, _vat_rows = decode_label_raster(
        src_tif_path=raw_label_tif,
        label_map_path=LABEL_MAP_PATH,
        block_name=block_name,
    )
    reproduced_5m = reproject_to_grid(
        src_path=None,
        grid=grid,
        resampling=Resampling.mode,
        dst_dtype=np.uint8,
        dst_nodata=DISK_NODATA,
        src_array=decoded_2m,
        src_profile=decoded_profile,
    )
    np.testing.assert_array_equal(reproduced_5m, existing_label)


@pytest.mark.data
@pytest.mark.parametrize("block_name", EXTRA_BLOCKS)
def test_t1c_4_extra_blocks_processed_and_features(block_name: str) -> None:
    """T1c.4: Extra blocks have valid EPSG:32610 5 m grids, label set, and feature bands."""
    block_dir = Path("data/processed") / block_name
    for fname in (
        "bathy.tif",
        "bs.tif",
        "bs_source.tif",
        "label.tif",
        "valid.tif",
        "features.tif",
        "feat_valid.tif",
        "meta.json",
        "features_meta.json",
        "norm_params.json",
        "video_obs.csv",
        f"tiles_{block_name}.csv",
    ):
        assert (block_dir / fname).is_file(), f"Missing {block_dir / fname}"

    feat_meta = json.loads((block_dir / "features_meta.json").read_text(encoding="utf-8"))
    with rasterio.open(block_dir / "features.tif") as fds:
        assert fds.crs.to_epsg() == 32610
        assert pytest.approx(abs(fds.transform.a), abs=1e-9) == 5.0
        assert pytest.approx(abs(fds.transform.e), abs=1e-9) == 5.0
        assert list(fds.descriptions) == list(feat_meta["band_names"])
        assert fds.count == int(feat_meta["n_bands"]) == 17

    shapes = set()
    transforms = set()
    for rname in (
        "bathy.tif",
        "bs.tif",
        "bs_source.tif",
        "label.tif",
        "valid.tif",
        "features.tif",
        "feat_valid.tif",
    ):
        with rasterio.open(block_dir / rname) as rds:
            assert rds.crs.to_epsg() == 32610
            assert pytest.approx(abs(rds.transform.a), abs=1e-9) == 5.0
            assert pytest.approx(abs(rds.transform.e), abs=1e-9) == 5.0
            shapes.add((rds.height, rds.width))
            transforms.add(tuple(rds.transform)[:6])
    assert len(shapes) == 1
    assert len(transforms) == 1

    with rasterio.open(block_dir / "label.tif") as lds:
        lbl = lds.read(1)
    assert set(np.unique(lbl).tolist()).issubset({0, 1, 2, 255})
