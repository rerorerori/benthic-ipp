"""Data download, label decoding, raster alignment, mosaicking, and tiling (M1b)."""

from benthic.data.align import (
    TargetGrid,
    compute_target_grid,
    describe_crs_transform,
    inspect_raster,
    render_block_preview,
    reproject_to_grid,
    write_geotiff,
)
from benthic.data.download import (
    USER_AGENT,
    DownloadRecord,
    download_manifest,
    safe_extract_zip,
)
from benthic.data.habitat import inspect_habitat_dbf
from benthic.data.labels import (
    DISK_NODATA,
    decode_label_array,
    decode_label_raster,
    disk_to_memory_labels,
    verify_vat_dbf,
)
from benthic.data.mosaic import (
    BS_SOURCE_NODATA,
    MosaicResult,
    build_backscatter_mosaic,
    compute_seam_label_stats,
)
from benthic.data.split import assign_spatial_blocks, tile_block_id, verify_no_pixel_overlap
from benthic.data.tiles import generate_tiles, summarize_tiles
from benthic.data.video import process_video_observations

__all__ = [
    "BS_SOURCE_NODATA",
    "DISK_NODATA",
    "DownloadRecord",
    "MosaicResult",
    "TargetGrid",
    "USER_AGENT",
    "assign_spatial_blocks",
    "build_backscatter_mosaic",
    "compute_seam_label_stats",
    "compute_target_grid",
    "decode_label_array",
    "decode_label_raster",
    "describe_crs_transform",
    "disk_to_memory_labels",
    "download_manifest",
    "generate_tiles",
    "inspect_habitat_dbf",
    "inspect_raster",
    "process_video_observations",
    "render_block_preview",
    "reproject_to_grid",
    "safe_extract_zip",
    "summarize_tiles",
    "tile_block_id",
    "verify_no_pixel_overlap",
    "verify_vat_dbf",
    "write_geotiff",
]
