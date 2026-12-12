"""Batched SSL latent embedding extraction to GeoTIFF rasters.

Never opens ``valid.tif``, ``label.tif``, or ``bs_source.tif``.

# docs/specs/02-features.md §M2b.5
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch

from benthic.features.ssl.model import ConvolutionalAutoencoder
from benthic.features.ssl.patches import (
    compute_valid_center_mask,
    extract_patch_batch,
    prepare_padded_rasters,
)
from benthic.features.ssl.train import resolve_device


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_patches_batched(
    model: ConvolutionalAutoencoder,
    bathy: np.ndarray,
    bs: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    patch_px: int,
    relief_scale_m: float,
    variant: str,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Encode center coordinates ``(rows, cols)`` in batches -> ``(N, latent_dim)`` float32."""
    n_points = len(rows)
    out = np.empty((n_points, model.latent_dim), dtype=np.float32)
    if n_points == 0:
        return out

    bathy_pad, bs_pad, valid_pad = prepare_padded_rasters(bathy, bs, patch_px=patch_px)
    model.eval()
    with torch.inference_mode():
        for start in range(0, n_points, batch_size):
            end = min(start + batch_size, n_points)
            p_np, _ = extract_patch_batch(
                bathy,
                bs,
                rows[start:end],
                cols[start:end],
                patch_px=patch_px,
                relief_scale_m=relief_scale_m,
                variant=variant,
                bathy_pad=bathy_pad,
                bs_pad=bs_pad,
                valid_pad=valid_pad,
            )
            x_t = torch.from_numpy(p_np).to(device=device, dtype=torch.float32)
            z_t = model.encode(x_t)
            out[start:end] = z_t.cpu().numpy().astype(np.float32, copy=False)
    return out


def extract_block_embeddings(
    block_dir: str | Path,
    ckpt_path: str | Path,
    *,
    infer_batch_size: int = 4096,
    device: str = "cuda",
    compression: str = "deflate",
) -> dict[str, Any]:
    """Encode all valid cells in ``block_dir`` and write ``ssl_<variant>.tif`` + metadata JSON."""
    t0 = time.perf_counter()
    block_path = Path(block_dir)
    ckpt_file = Path(ckpt_path)
    dev = resolve_device(device)

    ckpt = torch.load(ckpt_file, map_location=dev, weights_only=False)
    variant = str(ckpt["variant"])
    patch_px = int(ckpt["patch_px"])
    max_invalid_frac = float(ckpt["max_invalid_frac"])
    in_channels = int(ckpt["in_channels"])
    latent_dim = int(ckpt["latent_dim"])
    conv_channels = tuple(int(c) for c in ckpt["conv_channels"])
    relief_scale_m = float(ckpt["relief_scale_m"])

    model = ConvolutionalAutoencoder(
        in_channels=in_channels,
        latent_dim=latent_dim,
        conv_channels=conv_channels,
        patch_px=patch_px,
    ).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with rasterio.open(block_path / "bathy.tif") as ds_b:
        bathy = ds_b.read(1).astype(np.float32, copy=False)
        height, width = ds_b.shape
        crs = ds_b.crs
        transform = ds_b.transform
    with rasterio.open(block_path / "bs.tif") as ds_s:
        bs = ds_s.read(1).astype(np.float32, copy=False)

    valid_centers = compute_valid_center_mask(
        bathy, bs, patch_px=patch_px, max_invalid_frac=max_invalid_frac
    )
    rows, cols = np.nonzero(valid_centers)
    n_valid = int(len(rows))

    embeddings = encode_patches_batched(
        model,
        bathy,
        bs,
        rows,
        cols,
        patch_px=patch_px,
        relief_scale_m=relief_scale_m,
        variant=variant,
        batch_size=infer_batch_size,
        device=dev,
    )

    out_arr = np.full((latent_dim, height, width), np.nan, dtype=np.float32)
    if n_valid > 0:
        out_arr[:, rows, cols] = embeddings.T

    out_tif = block_path / f"ssl_{variant}.tif"
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": latent_dim,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": float("nan"),
        "compress": compression,
        "tiled": True,
    }
    band_names = [f"z{i:02d}" for i in range(latent_dim)]
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(out_arr)
        for idx, bname in enumerate(band_names, start=1):
            dst.set_band_description(idx, bname)

    band_stats: list[dict[str, Any]] = []
    for idx, bname in enumerate(band_names):
        if n_valid > 0:
            vals = embeddings[:, idx].astype(np.float64)
            band_stats.append(
                {
                    "band": bname,
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }
            )
        else:
            band_stats.append(
                {
                    "band": bname,
                    "min": float("nan"),
                    "max": float("nan"),
                    "mean": float("nan"),
                    "std": float("nan"),
                }
            )

    elapsed_s = time.perf_counter() - t0
    meta: dict[str, Any] = {
        "block": block_path.name,
        "variant": variant,
        "latent_dim": latent_dim,
        "relief_scale_m": relief_scale_m,
        "checkpoint_path": str(ckpt_file),
        "checkpoint_sha256": _sha256_file(ckpt_file),
        "n_valid_cells": n_valid,
        "total_cells": int(height * width),
        "band_stats": band_stats,
        "elapsed_s": elapsed_s,
        "device": str(dev),
    }
    meta_path = block_path / f"ssl_{variant}_meta.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta
