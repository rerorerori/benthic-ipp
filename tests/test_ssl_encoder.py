"""Unit tests for M2b self-supervised convolutional autoencoder (T2b.1-T2b.9).

All tests use small synthetic arrays/GeoTIFFs on CPU with analytically derived
expected values (docs/specs/02-features.md §M2b.6).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from rasterio.crs import CRS
from rasterio.transform import from_origin

from benthic.features.ssl.augment import apply_d4, inverse_d4
from benthic.features.ssl.extract import encode_patches_batched, extract_block_embeddings
from benthic.features.ssl.model import ConvolutionalAutoencoder, masked_mse_loss
from benthic.features.ssl.patches import (
    compute_split_candidate_mask,
    compute_valid_center_mask,
    extract_patch_batch,
)
from benthic.features.ssl.train import train_cae

# Named constants for T2b.6 learning test
LEARN_N_PATCHES: int = 64
LEARN_STEPS: int = 80
LEARN_MAX_LOSS_RATIO: float = 0.5


# ---------------------------------------------------------------------------
# T2b.1: Masked reconstruction loss
# ---------------------------------------------------------------------------
def test_t2b1_masked_loss_analytical() -> None:
    """T2b.1: Analytical masked MSE in float64, invalid-pixel invariance, and full-mask MSE."""
    # Shape (B=1, C=2, H=2, W=2)
    # Channel 0: target = [[1, 2], [3, 4]], pred = [[2, 2], [1, 100]]
    #   diffs^2 = [[1, 0], [4, 9216]]
    # Channel 1: target = [[0, 1], [2, 3]], pred = [[0, 3], [5, -50]]
    #   diffs^2 = [[0, 4], [9, 2809]]
    # Mask: [[1, 1], [1, 0]] -> 3 valid pixels * 2 channels = 6 valid entries
    # Analytical sum of squared diffs on valid entries:
    #   ch0: 1 + 0 + 4 = 5
    #   ch1: 0 + 4 + 9 = 13
    #   total = 18 / 6 = 3.0
    target = torch.tensor(
        [[[[1.0, 2.0], [3.0, 4.0]], [[0.0, 1.0], [2.0, 3.0]]]],
        dtype=torch.float64,
    )
    pred = torch.tensor(
        [[[[2.0, 2.0], [1.0, 100.0]], [[0.0, 3.0], [5.0, -50.0]]]],
        dtype=torch.float64,
    )
    mask = torch.tensor([[[[True, True], [True, False]]]])

    loss = masked_mse_loss(pred, target, mask)
    expected = 18.0 / 6.0  # 3.0 exactly
    assert float(loss.item()) == pytest.approx(expected, abs=1e-12, rel=0.0)

    # Modifying pred at invalid pixel (1, 1) must not change loss at all
    pred_mod = pred.clone()
    pred_mod[0, 0, 1, 1] = -99999.0
    pred_mod[0, 1, 1, 1] = 123456.0
    loss_mod = masked_mse_loss(pred_mod, target, mask)
    assert float(loss_mod.item()) == pytest.approx(expected, abs=1e-12, rel=0.0)

    # All-valid mask must equal plain MSE
    all_valid = torch.ones_like(mask, dtype=torch.bool)
    loss_full = masked_mse_loss(pred, target, all_valid)
    plain_mse = float(torch.mean((pred - target) ** 2).item())
    assert float(loss_full.item()) == pytest.approx(plain_mse, abs=1e-12, rel=0.0)


# ---------------------------------------------------------------------------
# T2b.2: D4 augmentation consistency
# ---------------------------------------------------------------------------
def _analytical_d4_coords(i: int, j: int, n: int, op_id: int) -> tuple[int, int]:
    """Analytical destination (i', j') of pixel (i, j) under D4 op_id in 0..7.

    Convention:
      op_id in 0..3: k = op_id counter-clockwise 90-degree rotations (np.rot90 k times).
      op_id in 4..7: horizontal flip (j -> n - 1 - j), then k = op_id - 4 CCW 90-deg rotations.
    Under one CCW 90-deg rotation on an n x n grid: (r, c) -> (n - 1 - c, r).
    """
    r, c = i, j
    if op_id >= 4:
        c = n - 1 - c
    k = op_id % 4
    for _ in range(k):
        r, c = n - 1 - c, r
    return r, c


def test_t2b2_d4_augmentation_consistency() -> None:
    """T2b.2: Analytical pixel map, patch-mask co-movement, 8 distinct ops, and exact inverse."""
    n = 4
    # Asymmetric 4x4 pattern with unique integer values 0..15 in ch0, 100..115 in ch1
    base_ch0 = np.arange(n * n, dtype=np.float32).reshape(n, n)
    base_ch1 = base_ch0 + 100.0
    patch = np.stack([base_ch0, base_ch1], axis=0)  # (2, 4, 4)

    # Asymmetric valid mask (only specific cells valid)
    mask = np.zeros((1, n, n), dtype=bool)
    valid_coords = [(0, 1), (0, 2), (1, 0), (2, 3), (3, 1)]
    for r, c in valid_coords:
        mask[0, r, c] = True

    seen_patterns: set[bytes] = set()
    for op_id in range(8):
        p_aug = apply_d4(patch, op_id)
        m_aug = apply_d4(mask, op_id)
        seen_patterns.add(p_aug.tobytes())

        # (i) Every pixel (i, j) moves to analytical destination (i', j')
        for i in range(n):
            for j in range(n):
                i_dst, j_dst = _analytical_d4_coords(i, j, n, op_id)
                assert p_aug[0, i_dst, j_dst] == patch[0, i, j]
                assert p_aug[1, i_dst, j_dst] == patch[1, i, j]
                # (ii) Mask moves identically with the patch
                assert bool(m_aug[0, i_dst, j_dst]) == bool(mask[0, i, j])

        # (iii) Inverse restores original patch and mask exactly
        p_inv = inverse_d4(p_aug, op_id)
        m_inv = inverse_d4(m_aug, op_id)
        np.testing.assert_array_equal(p_inv, patch)
        np.testing.assert_array_equal(m_inv, mask)

    # All 8 D4 transforms produce distinct outputs on asymmetric input
    assert len(seen_patterns) == 8


# ---------------------------------------------------------------------------
# T2b.3: Patch extraction, edge boundaries, invalid fraction, zero-mean relief
# ---------------------------------------------------------------------------
def test_t2b3_patch_extraction_boundaries_and_relief() -> None:
    """T2b.3: 102/103 invalid limit, c=13/c=12 & symmetric edges, invalid center, 0-mean relief."""
    h, w = 80, 80
    patch_px = 32
    max_invalid_frac = 0.10

    # Smooth non-constant bathymetry and backscatter
    rr, cc = np.meshgrid(
        np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij"
    )
    bathy = -20.0 - 0.25 * rr + 0.15 * cc
    bs = 0.1 * rr - 0.05 * cc

    # 1. Edge tests on fully valid raster:
    # Left: c=13 -> 3 cols OOB (96/1024 <= 0.10) kept; c=12 -> 4 cols (128/1024 > 0.10) rejected
    # Right: c=w-13 -> 3 cols OOB kept; c=w-12 -> 4 cols OOB rejected
    # Top: r=13 -> 3 rows OOB kept; r=12 -> 4 rows OOB rejected
    # Bottom: r=h-13 -> 3 rows OOB kept; r=h-12 -> 4 rows OOB rejected
    valid_centers = compute_valid_center_mask(
        bathy, bs, patch_px=patch_px, max_invalid_frac=max_invalid_frac
    )

    assert bool(valid_centers[40, 13]) is True
    assert bool(valid_centers[40, 12]) is False
    assert bool(valid_centers[40, w - 13]) is True
    assert bool(valid_centers[40, w - 12]) is False
    assert bool(valid_centers[13, 40]) is True
    assert bool(valid_centers[12, 40]) is False
    assert bool(valid_centers[h - 13, 40]) is True
    assert bool(valid_centers[h - 12, 40]) is False

    # 2. Exact 102 vs 103 invalid pixels inside an interior patch centered at (40, 40)
    # Patch rows: 24..55, cols: 24..55
    bathy_102 = bathy.copy()
    bs_102 = bs.copy()
    # Invalidate 102 pixels in top-left corner of the patch (not touching center (40, 40)):
    # 3 full rows (24, 25, 26) * 32 cols = 96 pixels + 6 pixels in row 27 = 102 pixels
    bathy_102[24:27, 24:56] = np.nan
    bathy_102[27, 24:30] = np.nan
    vc_102 = compute_valid_center_mask(
        bathy_102, bs_102, patch_px=patch_px, max_invalid_frac=max_invalid_frac
    )
    assert bool(vc_102[40, 40]) is True

    # Add 1 more invalid pixel (in bs, testing isfinite(bathy) & isfinite(bs)) -> 103 invalid
    bs_103 = bs_102.copy()
    bs_103[27, 30] = np.nan
    vc_103 = compute_valid_center_mask(
        bathy_102, bs_103, patch_px=patch_px, max_invalid_frac=max_invalid_frac
    )
    assert bool(vc_103[40, 40]) is False

    # 3. Invalid center pixel -> always rejected even if only 1 invalid pixel in patch
    bathy_c = bathy.copy()
    bathy_c[40, 40] = np.nan
    vc_c = compute_valid_center_mask(
        bathy_c, bs, patch_px=patch_px, max_invalid_frac=max_invalid_frac
    )
    assert bool(vc_c[40, 40]) is False

    # 4. Local relief channel has mean 0 over valid pixels, and invalid pixels are filled with 0.0
    patches_102, masks_102 = extract_patch_batch(
        bathy_102,
        bs_102,
        rows=np.array([40], dtype=np.int64),
        cols=np.array([40], dtype=np.int64),
        patch_px=patch_px,
        relief_scale_m=2.5,
        variant="depth_bs",
    )
    patches_edge, masks_edge = extract_patch_batch(
        bathy,
        bs,
        rows=np.array([40], dtype=np.int64),
        cols=np.array([13], dtype=np.int64),
        patch_px=patch_px,
        relief_scale_m=2.5,
        variant="depth_bs",
    )
    assert patches_102.shape == (1, 2, patch_px, patch_px)
    assert int(masks_102[0].sum()) == 1024 - 102
    assert int(masks_edge[0].sum()) == 1024 - 96

    for p_arr, m_arr in ((patches_102[0], masks_102[0, 0]), (patches_edge[0], masks_edge[0, 0])):
        relief_valid = p_arr[0][m_arr]
        assert float(np.mean(relief_valid)) == pytest.approx(0.0, abs=1e-6)
        # Invalid pixels must be strictly 0.0 in both channels
        assert np.all(p_arr[0][~m_arr] == 0.0)
        assert np.all(p_arr[1][~m_arr] == 0.0)


# ---------------------------------------------------------------------------
# T2b.4: Training domain & zero-leakage into test / outside tile footprints
# ---------------------------------------------------------------------------
def test_t2b4_domain_isolation_no_leakage() -> None:
    """T2b.4: Train/val candidate patches stay inside split footprints and never touch test."""
    # Grid of 3 spatial blocks horizontally (each 64 px wide), height 64 px
    h, w = 64, 192
    patch_px = 32
    half = patch_px // 2
    bathy = np.zeros((h, w), dtype=np.float32)
    bs = np.zeros((h, w), dtype=np.float32)

    # Place tiles strictly inside block 0 (train), block 1 (val), block 2 (test)
    rows_list: list[dict[str, int | str]] = []
    for split_name, col_offset in [("train", 0), ("val", 64), ("test", 128)]:
        for r0 in (0, 16, 32):
            for c0 in (0, 16, 32):
                rows_list.append(
                    {
                        "row": r0 + half,
                        "col": col_offset + c0 + half,
                        "split": split_name,
                        "label": 0,
                    }
                )
    tiles_df = pd.DataFrame(rows_list)

    train_mask = compute_split_candidate_mask(
        bathy, bs, tiles_df, split="train", patch_px=patch_px, max_invalid_frac=0.10
    )
    val_mask = compute_split_candidate_mask(
        bathy, bs, tiles_df, split="val", patch_px=patch_px, max_invalid_frac=0.10
    )

    assert int(train_mask.sum()) > 0
    assert int(val_mask.sum()) > 0

    def _covered_pixels(center_mask: np.ndarray) -> set[tuple[int, int]]:
        rs, cs = np.nonzero(center_mask)
        pix: set[tuple[int, int]] = set()
        for r, c in zip(rs.tolist(), cs.tolist(), strict=True):
            for rr in range(r - half, r - half + patch_px):
                for cc in range(c - half, c - half + patch_px):
                    pix.add((rr, cc))
        return pix

    train_pix = _covered_pixels(train_mask)
    val_pix = _covered_pixels(val_mask)

    # Every train pixel must lie in block 0 (cols 0..63), val in block 1 (cols 64..127)
    assert all(0 <= r < 64 and 0 <= c < 64 for r, c in train_pix)
    assert all(0 <= r < 64 and 64 <= c < 128 for r, c in val_pix)
    # Train and val patch pixel footprints are strictly disjoint
    assert train_pix.isdisjoint(val_pix)
    # Zero pixels in test block (cols 128..191)
    assert all(c < 128 for _, c in train_pix)
    assert all(c < 128 for _, c in val_pix)


# ---------------------------------------------------------------------------
# Helpers for T2b.5, T2b.6, T2b.7, T2b.8, T2b.9
# ---------------------------------------------------------------------------
def _make_synthetic_block(
    block_dir: Path,
    *,
    h: int = 96,
    w: int = 192,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Create synthetic bathy.tif, bs.tif, features.tif, and tiles_<block>.csv."""
    block_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rr, cc = np.meshgrid(np.linspace(0, 4 * np.pi, h), np.linspace(0, 8 * np.pi, w), indexing="ij")
    bathy = (-30.0 + 3.0 * np.sin(rr) * np.cos(cc) + 0.2 * rng.standard_normal((h, w))).astype(
        np.float32
    )
    bs = (1.5 * np.cos(rr + 0.5 * cc) + 0.2 * rng.standard_normal((h, w))).astype(np.float32)
    # Put a small invalid hole in the corner to test NaN handling
    bathy[:5, :5] = np.nan

    crs = CRS.from_epsg(32610)
    transform = from_origin(500000.0, 4150000.0, 5.0, 5.0)
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": float("nan"),
    }
    with rasterio.open(block_dir / "bathy.tif", "w", **profile) as ds:
        ds.write(bathy, 1)
    with rasterio.open(block_dir / "bs.tif", "w", **profile) as ds:
        ds.write(bs, 1)

    feat_profile = dict(profile, count=17)
    with rasterio.open(block_dir / "features.tif", "w", **feat_profile) as ds:
        ds.write(np.zeros((17, h, w), dtype=np.float32))

    half = 16
    tile_rows: list[dict[str, int | str]] = []
    for split_name, col_offset in [("train", 0), ("val", 64), ("test", 128)]:
        for r0 in range(0, h - 32 + 1, 16):
            for c0 in (0, 16, 32):
                tile_rows.append(
                    {
                        "row": r0 + half,
                        "col": col_offset + c0 + half,
                        "split": split_name,
                        "label": 0,
                    }
                )
    tiles_df = pd.DataFrame(tile_rows)
    tiles_df.to_csv(block_dir / f"tiles_{block_dir.name}.csv", index=False)
    return bathy, bs, tiles_df


def _small_train_config(
    block_dir: Path,
    out_dir: Path,
    *,
    seed: int = 7,
    max_epochs: int = 2,
    variant: str = "depth_bs",
) -> dict[str, object]:
    return {
        "processed_dir": str(block_dir.parent),
        "dev_block": block_dir.name,
        "variant": variant,
        "patch_px": 32,
        "max_invalid_frac": 0.10,
        "relief_scale_samples": 128,
        "model": {
            "latent_dim": 8,
            "conv_channels": [8, 16, 32],
        },
        "train": {
            "seed": seed,
            "device": "cpu",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "batch_size": 16,
            "max_epochs": max_epochs,
            "patches_per_epoch": 32,
            "n_val_patches": 16,
            "output_dir": str(out_dir),
        },
    }


# ---------------------------------------------------------------------------
# T2b.5: Seed reproducibility on CPU
# ---------------------------------------------------------------------------
def test_t2b5_seed_reproducibility_cpu(tmp_path: Path) -> None:
    """T2b.5: Same seed on CPU -> identical weights; different seed -> different weights."""
    block_dir = tmp_path / "processed" / "synth_block"
    _make_synthetic_block(block_dir, seed=0)

    cfg_a = _small_train_config(block_dir, tmp_path / "run_a", seed=42, max_epochs=2)
    cfg_b = _small_train_config(block_dir, tmp_path / "run_b", seed=42, max_epochs=2)
    cfg_c = _small_train_config(block_dir, tmp_path / "run_c", seed=99, max_epochs=2)

    train_cae(cfg_a)
    train_cae(cfg_b)
    train_cae(cfg_c)

    state_a = torch.load(
        tmp_path / "run_a" / "ckpt_last.pt", map_location="cpu", weights_only=False
    )["model_state_dict"]
    state_b = torch.load(
        tmp_path / "run_b" / "ckpt_last.pt", map_location="cpu", weights_only=False
    )["model_state_dict"]
    state_c = torch.load(
        tmp_path / "run_c" / "ckpt_last.pt", map_location="cpu", weights_only=False
    )["model_state_dict"]

    for key in state_a:
        assert torch.equal(state_a[key], state_b[key]), f"Mismatch for same seed in {key}"

    any_diff = any(not torch.equal(state_a[key], state_c[key]) for key in state_a)
    assert any_diff, "Different seeds produced identical weights"


# ---------------------------------------------------------------------------
# T2b.6: Learning on fixed synthetic patch set
# ---------------------------------------------------------------------------
def test_t2b6_learning_reduces_reconstruction_loss() -> None:
    """T2b.6: Fixed 64 synthetic patches -> after LEARN_STEPS steps, loss <= 0.5 * initial_loss."""
    rng = np.random.default_rng(123)
    coords = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    patches = np.zeros((LEARN_N_PATCHES, 2, 32, 32), dtype=np.float32)
    masks = np.ones((LEARN_N_PATCHES, 1, 32, 32), dtype=bool)
    for i in range(LEARN_N_PATCHES):
        fx = float(rng.uniform(0.5, 2.0))
        fy = float(rng.uniform(0.5, 2.0))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        patches[i, 0] = np.sin(np.pi * fx * xx + phase) * np.cos(np.pi * fy * yy)
        patches[i, 1] = np.cos(np.pi * fx * yy - phase)

    x_t = torch.from_numpy(patches)
    m_t = torch.from_numpy(masks)

    gen = torch.Generator(device="cpu").manual_seed(123)
    model = ConvolutionalAutoencoder(
        in_channels=2, latent_dim=16, conv_channels=(16, 32, 64), generator=gen
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)

    with torch.no_grad():
        init_loss = float(masked_mse_loss(model(x_t), x_t, m_t).item())

    model.train()
    for _ in range(LEARN_STEPS):
        optimizer.zero_grad(set_to_none=True)
        recon = model(x_t)
        loss = masked_mse_loss(recon, x_t, m_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        final_loss = float(masked_mse_loss(model(x_t), x_t, m_t).item())

    assert final_loss <= LEARN_MAX_LOSS_RATIO * init_loss, (
        f"final_loss={final_loss:.6f} > {LEARN_MAX_LOSS_RATIO} * init_loss={init_loss:.6f}"
    )


# ---------------------------------------------------------------------------
# T2b.7: Batched vs unbatched inference parity
# ---------------------------------------------------------------------------
def test_t2b7_batched_inference_parity() -> None:
    """T2b.7: Batched and unbatched latent vectors match within 1e-5."""
    h, w = 80, 80
    rng = np.random.default_rng(7)
    bathy = rng.standard_normal((h, w)).astype(np.float32)
    bs = rng.standard_normal((h, w)).astype(np.float32)
    rows = np.arange(20, 55, dtype=np.int64)
    cols = np.arange(20, 55, dtype=np.int64)

    gen = torch.Generator(device="cpu").manual_seed(7)
    model = ConvolutionalAutoencoder(
        in_channels=2, latent_dim=8, conv_channels=(8, 16, 32), generator=gen
    )
    model.eval()

    z_batched = encode_patches_batched(
        model,
        bathy,
        bs,
        rows,
        cols,
        patch_px=32,
        relief_scale_m=1.0,
        variant="depth_bs",
        batch_size=7,
        device=torch.device("cpu"),
    )
    z_full = encode_patches_batched(
        model,
        bathy,
        bs,
        rows,
        cols,
        patch_px=32,
        relief_scale_m=1.0,
        variant="depth_bs",
        batch_size=len(rows),
        device=torch.device("cpu"),
    )
    np.testing.assert_allclose(z_batched, z_full, atol=1e-5, rtol=0.0)


# ---------------------------------------------------------------------------
# T2b.8: Output GeoTIFF raster contract
# ---------------------------------------------------------------------------
def test_t2b8_raster_contract(tmp_path: Path) -> None:
    """T2b.8: ssl_<variant>.tif matches features.tif shape/CRS/transform, NaN on rejected."""
    block_dir = tmp_path / "processed" / "synth_block"
    bathy, bs, _ = _make_synthetic_block(block_dir, h=64, w=192, seed=3)

    out_dir = tmp_path / "ssl_out"
    cfg = _small_train_config(block_dir, out_dir, seed=5, max_epochs=1, variant="depth_bs")
    train_cae(cfg)

    ckpt_path = out_dir / "ckpt_best.pt"
    meta = extract_block_embeddings(
        block_dir=block_dir,
        ckpt_path=ckpt_path,
        infer_batch_size=256,
        device="cpu",
    )

    ssl_tif = block_dir / "ssl_depth_bs.tif"
    assert ssl_tif.exists()
    assert (block_dir / "ssl_depth_bs_meta.json").exists()

    with rasterio.open(block_dir / "features.tif") as ds_feat, rasterio.open(ssl_tif) as ds_ssl:
        assert ds_ssl.shape == ds_feat.shape
        assert ds_ssl.crs == ds_feat.crs
        assert ds_ssl.transform == ds_feat.transform
        assert ds_ssl.count == 8
        assert list(ds_ssl.descriptions) == [f"z{i:02d}" for i in range(8)]
        arr = ds_ssl.read()

    expected_valid = compute_valid_center_mask(bathy, bs, patch_px=32, max_invalid_frac=0.10)
    assert meta["n_valid_cells"] == int(expected_valid.sum())
    # All bands finite on kept cells, all bands NaN on rejected cells
    assert np.all(np.isfinite(arr[:, expected_valid]))
    assert np.all(np.isnan(arr[:, ~expected_valid]))


# ---------------------------------------------------------------------------
# T2b.9: Resume from ckpt_last.pt matches uninterrupted run
# ---------------------------------------------------------------------------
def test_t2b9_resume_matches_uninterrupted_cpu(tmp_path: Path) -> None:
    """T2b.9: Stop at epoch 2 and resume to 4 matches uninterrupted 4-epoch weights (tol 1e-6)."""
    block_dir = tmp_path / "processed" / "synth_block"
    _make_synthetic_block(block_dir, seed=11)

    # Uninterrupted 4 epochs
    cfg_full = _small_train_config(block_dir, tmp_path / "full", seed=21, max_epochs=4)
    train_cae(cfg_full)

    # Interrupted: 2 epochs, then resume to 4 epochs
    cfg_part1 = _small_train_config(block_dir, tmp_path / "resumed", seed=21, max_epochs=2)
    train_cae(cfg_part1)
    cfg_part2 = _small_train_config(block_dir, tmp_path / "resumed", seed=21, max_epochs=4)
    train_cae(cfg_part2)

    state_full = torch.load(
        tmp_path / "full" / "ckpt_last.pt", map_location="cpu", weights_only=False
    )["model_state_dict"]
    state_res = torch.load(
        tmp_path / "resumed" / "ckpt_last.pt", map_location="cpu", weights_only=False
    )["model_state_dict"]

    for key in state_full:
        max_diff = float(torch.max(torch.abs(state_full[key] - state_res[key])).item())
        assert max_diff <= 1e-6, f"Resume drift in {key}: max_diff={max_diff:.3e}"
