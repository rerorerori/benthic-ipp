"""CLI entry point for M1b alignment, mosaic, video, habitat inventory, tiling, and previews."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling

from benthic.common import add_config_args, load_config
from benthic.data.align import (
    compute_target_grid,
    describe_crs_transform,
    inspect_raster,
    render_block_preview,
    reproject_to_grid,
    write_geotiff,
)
from benthic.data.habitat import inspect_habitat_dbf
from benthic.data.labels import DISK_NODATA, decode_label_raster
from benthic.data.mosaic import (
    BS_SOURCE_NODATA,
    build_backscatter_mosaic,
    compute_seam_label_stats,
)
from benthic.data.tiles import generate_tiles, summarize_tiles
from benthic.data.video import process_video_observations


def _find_single_file(root: Path, suffixes: tuple[str, ...]) -> Path:
    """Find exactly one file matching ``suffixes`` (case-insensitive) under ``root``."""
    matches = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected 1 file with suffixes {suffixes} under {root}, found {len(matches)}: "
            f"{[str(m) for m in matches]}"
        )
    return matches[0]


def _find_vat_dbf(tif_path: Path) -> Path:
    """Locate the ``.tif.vat.dbf`` accompanying ``tif_path``."""
    direct = Path(f"{tif_path}.vat.dbf")
    if direct.is_file():
        return direct
    matches = sorted(tif_path.parent.rglob("*.vat.dbf"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Could not locate .vat.dbf for {tif_path}.")


def process_block(
    block_cfg: dict[str, Any],
    data_cfg: dict[str, Any],
    label_map: dict[str, Any],
) -> dict[str, Any]:
    """Run the full M1b pipeline for a single USGS CSMP block."""
    block_name: str = block_cfg["name"]
    role: str = block_cfg["role"]
    raw_block_dir = Path(data_cfg["raw_dir"]) / block_name
    out_dir = Path(data_cfg["processed_dir"]) / block_name
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = Path(data_cfg["figures_dir"])

    target_crs: str = data_cfg["grid"]["crs"]
    res_m: float = float(data_cfg["grid"]["res_m"])

    # Locate extracted files from manifest entries
    bathy_path: Path | None = None
    label_path: Path | None = None
    video_shp_path: Path | None = None
    habitat_dbf_path: Path | None = None
    bs_entries: list[dict[str, Any]] = []

    for entry in block_cfg["files"]:
        layer = entry["layer"]
        stem = Path(entry["filename"]).stem
        extract_dir = raw_block_dir / layer / stem
        if not extract_dir.is_dir():
            raise FileNotFoundError(f"Extracted directory missing: {extract_dir}")

        if layer == "bathy":
            bathy_path = _find_single_file(extract_dir, (".tif", ".tiff"))
        elif layer == "label":
            label_path = _find_single_file(extract_dir, (".tif", ".tiff"))
        elif layer == "backscatter":
            bs_tif = _find_single_file(extract_dir, (".tif", ".tiff"))
            bs_entries.append(
                {
                    "path": bs_tif,
                    "sensor": entry.get("sensor", stem),
                    "filename": bs_tif.name,
                    "zip_filename": entry["filename"],
                }
            )
        elif layer == "video_obs":
            video_shp_path = _find_single_file(extract_dir, (".shp",))
        elif layer == "habitat_polygons":
            habitat_dbf_path = _find_single_file(extract_dir, (".dbf",))

    assert bathy_path is not None
    assert label_path is not None
    assert video_shp_path is not None
    assert habitat_dbf_path is not None

    # 1) Inspect all input rasters directly with rasterio + audit CRS transforms
    input_rasters: list[dict[str, Any]] = []
    crs_transforms: dict[str, Any] = {}
    for layer_name, rpath in [
        ("bathy", bathy_path),
        ("label", label_path),
        *[(f"backscatter:{e['sensor']}", Path(e["path"])) for e in bs_entries],
    ]:
        info = inspect_raster(rpath)
        info["layer"] = layer_name
        input_rasters.append(info)
        with rasterio.open(rpath) as src:
            crs_transforms[layer_name] = describe_crs_transform(src.crs, target_crs)

    # 2) Compute common 5 m intersection grid (bathy ∩ label)
    grid = compute_target_grid([bathy_path, label_path], target_crs=target_crs, res_m=res_m)

    # 3) Decode label at native 2 m resolution with mandatory VAT check, then mode-resample
    vat_path = _find_vat_dbf(label_path)
    decoded_2m, decoded_profile, vat_rows = decode_label_raster(
        src_tif_path=label_path,
        label_map_path=data_cfg["label_map_path"],
        vat_path=vat_path,
    )
    label_5m = reproject_to_grid(
        src_path=None,
        grid=grid,
        resampling=Resampling.mode,
        dst_dtype=np.uint8,
        dst_nodata=DISK_NODATA,
        src_array=decoded_2m,
        src_profile=decoded_profile,
    )
    del decoded_2m

    # 4) Reproject bathymetry (average, 2 -> 5 m)
    bathy_5m = reproject_to_grid(
        src_path=bathy_path,
        grid=grid,
        resampling=Resampling.average,
        dst_dtype=np.float32,
        dst_nodata=np.nan,
    )

    # 5) Backscatter per-sensor robust normalization + coverage-priority mosaic
    mosaic_res = build_backscatter_mosaic(bs_entries, grid=grid)

    # 6) Valid mask: all three layers valid
    valid_5m = (
        np.isfinite(bathy_5m)
        & np.isfinite(mosaic_res.mosaic)
        & (label_5m != DISK_NODATA)
    ).astype(np.uint8)

    # Write processed rasters
    write_geotiff(out_dir / "bathy.tif", bathy_5m, grid, nodata=np.nan)
    write_geotiff(out_dir / "bs.tif", mosaic_res.mosaic, grid, nodata=np.nan)
    write_geotiff(out_dir / "bs_source.tif", mosaic_res.bs_source, grid, nodata=BS_SOURCE_NODATA)
    write_geotiff(out_dir / "label.tif", label_5m, grid, nodata=DISK_NODATA)
    write_geotiff(out_dir / "valid.tif", valid_5m, grid, nodata=0)

    # Save norm_params.json
    (out_dir / "norm_params.json").write_text(
        json.dumps(mosaic_res.norm_params, indent=2),
        encoding="utf-8",
    )

    # Area and class distribution on valid pixels
    valid_pixels = int(np.sum(valid_5m == 1))
    valid_area_km2 = valid_pixels * (res_m * res_m) / 1_000_000.0
    valid_labels = label_5m[valid_5m == 1]
    class_counts = {c: int(np.sum(valid_labels == c)) for c in range(3)}
    class_pct = {
        c: round(100.0 * cnt / valid_pixels, 2) if valid_pixels > 0 else 0.0
        for c, cnt in class_counts.items()
    }
    seam_stats = compute_seam_label_stats(
        bs_source=mosaic_res.bs_source,
        label=label_5m,
        valid=valid_5m,
        num_classes=3,
    )

    # 7) Video observations
    _video_df, video_summary = process_video_observations(
        shp_path=video_shp_path,
        grid=grid,
        label_array=label_5m,
        valid_array=valid_5m,
        label_map=label_map,
        out_csv_path=out_dir / "video_obs.csv",
    )

    # 8) Habitat polygon DBF inventory (no rasterization)
    habitat_summary = inspect_habitat_dbf(habitat_dbf_path)

    # 9) Tile index generation + spatial block split (dev only)
    tiles_cfg = data_cfg["tiles"]
    split_cfg = data_cfg["split"]
    ratios = (
        float(split_cfg["ratios"]["train"]),
        float(split_cfg["ratios"]["val"]),
        float(split_cfg["ratios"]["test"]),
    )
    tiles_df = generate_tiles(
        valid=valid_5m,
        label=label_5m,
        role=role,
        res_m=res_m,
        patch_px=int(tiles_cfg["patch_px"]),
        stride_px=int(tiles_cfg["stride_px"]),
        min_valid_frac=float(tiles_cfg["min_valid_frac"]),
        block_m=float(split_cfg["block_m"]),
        split_ratios=ratios,
        seed=int(split_cfg["seed"]),
        out_csv_path=out_dir / f"tiles_{block_name}.csv",
    )
    tiles_summary = summarize_tiles(tiles_df, num_classes=3)

    # 10) Preview PNG
    sensor_names = [item["sensor"] for item in mosaic_res.norm_params]
    preview_path = render_block_preview(
        bathy=bathy_5m,
        bs=mosaic_res.mosaic,
        label=label_5m,
        bs_source=mosaic_res.bs_source,
        sensor_names=sensor_names,
        block_title=f"{block_cfg['display_name']} ({role}) — 5 m EPSG:32610",
        out_png_path=figures_dir / f"data_{block_name}.png",
    )

    meta = {
        "block": block_name,
        "display_name": block_cfg["display_name"],
        "role": role,
        "grid": grid.to_dict(),
        "input_rasters": input_rasters,
        "crs_transforms": crs_transforms,
        "vat_verified_rows": len(vat_rows),
        "valid_pixels": valid_pixels,
        "valid_area_km2": round(valid_area_km2, 4),
        "class_counts": class_counts,
        "class_pct": class_pct,
        "backscatter_mosaic": mosaic_res.norm_params,
        "backscatter_seam_stats": seam_stats,
        "video_obs": video_summary,
        "habitat_inventory": habitat_summary,
        "tiles": {
            "patch_px": int(tiles_cfg["patch_px"]),
            "stride_px": int(tiles_cfg["stride_px"]),
            "min_valid_frac": float(tiles_cfg["min_valid_frac"]),
            "block_m": float(split_cfg["block_m"]),
            "seed": int(split_cfg["seed"]),
            **tiles_summary,
        },
        "preview_png": str(preview_path),
        "preview_png_bytes": int(preview_path.stat().st_size),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    """Process all blocks (or a single block) from configs/data.yaml."""
    parser = argparse.ArgumentParser(
        description="Run M1b alignment, mosaic, video, habitat, and tiling pipeline."
    )
    add_config_args(parser)
    parser.add_argument(
        "--block",
        type=str,
        default=None,
        help="Optional single block name to process.",
    )
    args = parser.parse_args()

    data_cfg = load_config(args.config, overrides=args.overrides)
    manifest = load_config(data_cfg["manifest_path"])
    label_map = load_config(data_cfg["label_map_path"])

    blocks = manifest["blocks"]
    if args.block is not None:
        blocks = [b for b in blocks if b["name"] == args.block]
        if not blocks:
            raise ValueError(f"Block {args.block!r} not found in manifest.")

    for block_cfg in blocks:
        meta = process_block(block_cfg, data_cfg, label_map)
        print(
            f"[{meta['block']} ({meta['role']})] "
            f"grid={meta['grid']['width']}x{meta['grid']['height']} @ {meta['grid']['res_m']}m | "
            f"valid={meta['valid_area_km2']:.2f} km^2 | "
            f"classes={meta['class_pct']} | "
            f"video_agree={meta['video_obs']['overall_agreement_pct']}% "
            f"(n={meta['video_obs']['points_paired_with_sc']}) | "
            f"tiles={meta['tiles']['total_tiles']} | "
            f"png={meta['preview_png']} ({meta['preview_png_bytes'] / 1024:.1f} KiB)"
        )


if __name__ == "__main__":
    main()
