"""Self-supervised CAE training loop with checkpointing and deterministic resume.

# docs/specs/02-features.md §M2b.4
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import torch

from benthic.common.seed import make_rng, make_torch_generator
from benthic.features.ssl.augment import NUM_D4_OPS, apply_d4_batch
from benthic.features.ssl.model import ConvolutionalAutoencoder, masked_mse_loss
from benthic.features.ssl.patches import (
    VALID_VARIANTS,
    compute_relief_scale,
    compute_split_candidate_mask,
    extract_patch_batch,
    prepare_padded_rasters,
)

LOGGER = logging.getLogger(__name__)
_VAL_SEED_OFFSET: int = 100_003
_SCALE_SEED_OFFSET: int = 200_003


def resolve_device(requested: str) -> torch.device:
    """Resolve device string; fall back to CPU with a logged warning if CUDA is unavailable."""
    req = str(requested).lower()
    if req.startswith("cuda") and not torch.cuda.is_available():
        LOGGER.warning("CUDA requested (%s) but not available; falling back to CPU.", requested)
        return torch.device("cpu")
    return torch.device(req)


def _variant_channels(variant: str) -> int:
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VALID_VARIANTS}.")
    return 2 if variant == "depth_bs" else 1


def _evaluate_val_loss(
    model: ConvolutionalAutoencoder,
    bathy: np.ndarray,
    bs: np.ndarray,
    bathy_pad: np.ndarray,
    bs_pad: np.ndarray,
    valid_pad: np.ndarray,
    val_rows: np.ndarray,
    val_cols: np.ndarray,
    *,
    patch_px: int,
    relief_scale_m: float,
    variant: str,
    batch_size: int,
    device: torch.device,
) -> float:
    """Evaluate exact masked MSE over the fixed validation patch set."""
    model.eval()
    total_sq_err = 0.0
    total_valid_entries = 0.0
    n_val = len(val_rows)

    with torch.inference_mode():
        for start in range(0, n_val, batch_size):
            end = min(start + batch_size, n_val)
            p_np, m_np = extract_patch_batch(
                bathy,
                bs,
                val_rows[start:end],
                val_cols[start:end],
                patch_px=patch_px,
                relief_scale_m=relief_scale_m,
                variant=variant,
                bathy_pad=bathy_pad,
                bs_pad=bs_pad,
                valid_pad=valid_pad,
            )
            x_t = torch.from_numpy(p_np).to(device=device, dtype=torch.float32)
            m_t = torch.from_numpy(m_np).to(device=device, dtype=torch.bool)
            recon = model(x_t)
            m_exp = m_t.expand_as(recon)
            diff = torch.where(m_exp, recon - x_t, torch.zeros_like(recon))
            total_sq_err += float((diff * diff).sum().item())
            total_valid_entries += float(m_exp.sum().item())

    return total_sq_err / max(total_valid_entries, 1.0)


def train_cae(config: dict[str, Any]) -> dict[str, Any]:
    """Train (or resume) a ConvolutionalAutoencoder on HMB train/val tile footprints.

    Returns the metadata dictionary written to ``<output_dir>/meta.json``.
    """
    proc_dir = Path(config["processed_dir"])
    dev_block = str(config["dev_block"])
    block_dir = proc_dir / dev_block
    variant = str(config["variant"])
    patch_px = int(config["patch_px"])
    max_invalid_frac = float(config["max_invalid_frac"])
    relief_scale_samples = int(config["relief_scale_samples"])

    model_cfg = config["model"]
    latent_dim = int(model_cfg["latent_dim"])
    conv_channels = tuple(int(c) for c in model_cfg["conv_channels"])
    in_channels = _variant_channels(variant)

    train_cfg = config["train"]
    seed = int(train_cfg["seed"])
    device = resolve_device(str(train_cfg["device"]))
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg["weight_decay"])
    batch_size = int(train_cfg["batch_size"])
    max_epochs = int(train_cfg["max_epochs"])
    patches_per_epoch = int(train_cfg["patches_per_epoch"])
    n_val_patches = int(train_cfg["n_val_patches"])

    if "output_dir" in train_cfg and train_cfg["output_dir"]:
        out_dir = Path(str(train_cfg["output_dir"]))
    else:
        out_root = Path(str(train_cfg.get("output_root", "results/m2b")))
        out_dir = out_root / f"ssl_{variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load acoustic rasters only (never valid.tif, label.tif, bs_source.tif)
    with rasterio.open(block_dir / "bathy.tif") as ds_b:
        bathy = ds_b.read(1).astype(np.float32, copy=False)
    with rasterio.open(block_dir / "bs.tif") as ds_s:
        bs = ds_s.read(1).astype(np.float32, copy=False)

    tiles_df = pd.read_csv(block_dir / f"tiles_{dev_block}.csv")

    train_cand_mask = compute_split_candidate_mask(
        bathy, bs, tiles_df, split="train", patch_px=patch_px, max_invalid_frac=max_invalid_frac
    )
    val_cand_mask = compute_split_candidate_mask(
        bathy, bs, tiles_df, split="val", patch_px=patch_px, max_invalid_frac=max_invalid_frac
    )
    train_rows, train_cols = np.nonzero(train_cand_mask)
    val_all_rows, val_all_cols = np.nonzero(val_cand_mask)
    n_train_cand = int(len(train_rows))
    n_val_cand = int(len(val_all_rows))
    if n_train_cand == 0 or n_val_cand == 0:
        raise RuntimeError(
            f"Empty SSL candidate set: n_train_cand={n_train_cand}, n_val_cand={n_val_cand}."
        )

    # Fixed seeded validation patch centers
    val_rng = make_rng(seed + _VAL_SEED_OFFSET)
    n_val_use = min(n_val_patches, n_val_cand)
    val_idx = val_rng.choice(n_val_cand, size=n_val_use, replace=False)
    val_rows = val_all_rows[val_idx]
    val_cols = val_all_cols[val_idx]

    bathy_pad, bs_pad, valid_pad = prepare_padded_rasters(bathy, bs, patch_px=patch_px)

    # Model and optimizer
    init_gen = make_torch_generator(seed, device="cpu")
    model = ConvolutionalAutoencoder(
        in_channels=in_channels,
        latent_dim=latent_dim,
        conv_channels=conv_channels,
        patch_px=patch_px,
        generator=init_gen,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_rng = make_rng(seed)
    ckpt_last_path = out_dir / "ckpt_last.pt"
    ckpt_best_path = out_dir / "ckpt_best.pt"
    log_csv_path = out_dir / "train_log.csv"

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    total_elapsed_s = 0.0

    if ckpt_last_path.exists():
        ckpt = torch.load(ckpt_last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        train_rng.bit_generator.state = ckpt["rng_state"]
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt["best_val_loss"])
        best_epoch = int(ckpt["best_epoch"])
        relief_scale_m = float(ckpt["relief_scale_m"])
        total_elapsed_s = float(ckpt.get("total_elapsed_s", 0.0))
        LOGGER.info(
            "Resumed SSL training (%s) from epoch %d (best_val_loss=%.6f @ epoch %d).",
            variant,
            start_epoch - 1,
            best_val_loss,
            best_epoch,
        )
    else:
        relief_scale_m = compute_relief_scale(
            bathy,
            bs,
            train_rows,
            train_cols,
            patch_px=patch_px,
            n_samples=relief_scale_samples,
            seed=seed + _SCALE_SEED_OFFSET,
        )
        with log_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["epoch", "train_loss", "val_loss", "elapsed_s"])

    n_params = model.count_parameters()

    for epoch in range(start_epoch, max_epochs + 1):
        t0 = time.perf_counter()
        model.train()

        # Sample patches_per_epoch uniformly with replacement from train candidates
        sample_idx = train_rng.integers(0, n_train_cand, size=patches_per_epoch)
        op_ids = train_rng.integers(0, NUM_D4_OPS, size=patches_per_epoch)

        epoch_sq_err = 0.0
        epoch_valid_entries = 0.0

        for start in range(0, patches_per_epoch, batch_size):
            end = min(start + batch_size, patches_per_epoch)
            b_idx = sample_idx[start:end]
            p_np, m_np = extract_patch_batch(
                bathy,
                bs,
                train_rows[b_idx],
                train_cols[b_idx],
                patch_px=patch_px,
                relief_scale_m=relief_scale_m,
                variant=variant,
                bathy_pad=bathy_pad,
                bs_pad=bs_pad,
                valid_pad=valid_pad,
            )
            p_np, m_np = apply_d4_batch(p_np, m_np, op_ids[start:end])

            x_t = torch.from_numpy(p_np).to(device=device, dtype=torch.float32)
            m_t = torch.from_numpy(m_np).to(device=device, dtype=torch.bool)

            optimizer.zero_grad(set_to_none=True)
            recon = model(x_t)
            loss = masked_mse_loss(recon, x_t, m_t)
            loss.backward()
            optimizer.step()

            n_valid_b = float(m_t.expand_as(recon).sum().item())
            epoch_sq_err += float(loss.item()) * n_valid_b
            epoch_valid_entries += n_valid_b

        train_loss = epoch_sq_err / max(epoch_valid_entries, 1.0)
        val_loss = _evaluate_val_loss(
            model,
            bathy,
            bs,
            bathy_pad,
            bs_pad,
            valid_pad,
            val_rows,
            val_cols,
            patch_px=patch_px,
            relief_scale_m=relief_scale_m,
            variant=variant,
            batch_size=batch_size,
            device=device,
        )
        epoch_s = time.perf_counter() - t0
        total_elapsed_s += epoch_s

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_payload = {
                "variant": variant,
                "patch_px": patch_px,
                "max_invalid_frac": max_invalid_frac,
                "in_channels": in_channels,
                "latent_dim": latent_dim,
                "conv_channels": list(conv_channels),
                "relief_scale_m": relief_scale_m,
                "epoch": epoch,
                "val_loss": val_loss,
                "model_state_dict": model.state_dict(),
            }
            torch.save(best_payload, ckpt_best_path)

        last_payload = {
            "variant": variant,
            "patch_px": patch_px,
            "max_invalid_frac": max_invalid_frac,
            "in_channels": in_channels,
            "latent_dim": latent_dim,
            "conv_channels": list(conv_channels),
            "relief_scale_m": relief_scale_m,
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "total_elapsed_s": total_elapsed_s,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "rng_state": train_rng.bit_generator.state,
        }
        torch.save(last_payload, ckpt_last_path)

        with log_csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([epoch, f"{train_loss:.8f}", f"{val_loss:.8f}", f"{epoch_s:.3f}"])

        print(
            f"[ssl:{variant}] epoch {epoch:3d}/{max_epochs} "
            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
            f"best={best_val_loss:.6f}@{best_epoch} ({epoch_s:.2f}s)",
            flush=True,
        )

    meta: dict[str, Any] = {
        "variant": variant,
        "dev_block": dev_block,
        "device": str(device),
        "n_params": n_params,
        "relief_scale_m": relief_scale_m,
        "n_train_candidates": n_train_cand,
        "n_val_candidates": n_val_cand,
        "n_val_patches_used": int(n_val_use),
        "max_epochs": max_epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "total_elapsed_s": total_elapsed_s,
        "ckpt_best": str(ckpt_best_path),
        "ckpt_last": str(ckpt_last_path),
        "config": config,
    }
    meta_path = out_dir / "meta.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta
