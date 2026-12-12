"""Handcrafted multi-scale bathymetry and backscatter features (M2a)."""

from __future__ import annotations

from benthic.features.backscatter import compute_backscatter_features
from benthic.features.stack import (
    FeatureStack,
    build_and_write_block_features,
    build_feature_stack,
    is_backscatter_band,
    summarize_feature_stack,
)
from benthic.features.terrain import (
    compute_bpi,
    compute_curvatures,
    compute_horn_slope_aspect,
    compute_terrain_features,
    compute_vrm,
    make_annulus_footprint,
    make_disk_footprint,
)

__all__ = [
    "FeatureStack",
    "build_and_write_block_features",
    "build_feature_stack",
    "compute_backscatter_features",
    "compute_bpi",
    "compute_curvatures",
    "compute_horn_slope_aspect",
    "compute_terrain_features",
    "compute_vrm",
    "is_backscatter_band",
    "make_annulus_footprint",
    "make_disk_footprint",
    "summarize_feature_stack",
]
