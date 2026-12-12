"""Offline unit tests for tile generation and leak-free spatial block splitting (T1.3, T1.4)."""

from __future__ import annotations

import numpy as np
import pytest

from benthic.data.split import assign_spatial_blocks, verify_no_pixel_overlap
from benthic.data.tiles import generate_tiles


def _make_synthetic_valid_and_label(
    height: int = 600,
    width: int = 600,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a 600x600 (3x3 blocks of 200 px) synthetic valid mask and 3-class label."""
    valid = np.ones((height, width), dtype=np.uint8)
    # Put an invalid stripe to test >= 90% valid filtering
    valid[:40, :40] = 0
    rows, cols = np.indices((height, width))
    label = ((rows // 100 + cols // 100) % 3).astype(np.uint8)
    label[valid == 0] = 255
    return valid, label


def test_t1_3_spatial_split_has_zero_pixel_overlap() -> None:
    """T1.3: No pixel is shared between train, val, and test tiles."""
    valid, label = _make_synthetic_valid_and_label(height=600, width=600)
    patch_px = 32
    df = generate_tiles(
        valid=valid,
        label=label,
        role="dev",
        res_m=5.0,
        patch_px=patch_px,
        stride_px=16,
        min_valid_frac=0.9,
        block_m=1000.0,
        split_ratios=(0.6, 0.2, 0.2),
        seed=42,
    )

    assert len(df) > 0
    assert set(df["split"].unique()) == {"train", "val", "test"}
    assert set(df["label"].unique()).issubset({0, 1, 2})
    assert verify_no_pixel_overlap(df, patch_px=patch_px)

    # Every tile must have >= 90% valid pixels and valid center
    half = patch_px // 2
    for row, col, lbl in zip(df["row"], df["col"], df["label"], strict=True):
        assert valid[row, col] == 1
        assert label[row, col] == lbl
        win = valid[row - half : row - half + patch_px, col - half : col - half + patch_px]
        assert win.shape == (patch_px, patch_px)
        assert float(win.mean()) >= 0.9


def test_t1_4_split_seed_reproducibility_and_sensitivity() -> None:
    """T1.4: Same seed gives identical split; different seed gives different split."""
    valid, label = _make_synthetic_valid_and_label(height=600, width=600)
    kwargs = {
        "valid": valid,
        "label": label,
        "role": "dev",
        "res_m": 5.0,
        "patch_px": 32,
        "stride_px": 32,
        "min_valid_frac": 0.9,
        "block_m": 1000.0,
        "split_ratios": (0.6, 0.2, 0.2),
    }

    df_a = generate_tiles(seed=42, **kwargs)
    df_b = generate_tiles(seed=42, **kwargs)
    df_c = generate_tiles(seed=99, **kwargs)

    assert df_a.equals(df_b)
    assert not df_a["split"].equals(df_c["split"])


def test_test_role_block_assigns_all_tiles_to_test() -> None:
    """Test-role blocks (e.g. Bodega Head) assign all valid tiles to 'test' without splitting."""
    valid, label = _make_synthetic_valid_and_label(height=200, width=200)
    df = generate_tiles(
        valid=valid,
        label=label,
        role="test",
        res_m=5.0,
        patch_px=32,
        stride_px=32,
        min_valid_frac=0.9,
        block_m=1000.0,
        split_ratios=(0.6, 0.2, 0.2),
        seed=42,
    )
    assert len(df) > 0
    assert set(df["split"].unique()) == {"test"}


def test_assign_spatial_blocks_validates_ratios() -> None:
    """Split ratios not summing to 1 raise ValueError."""
    with pytest.raises(ValueError, match="sum to 1"):
        assign_spatial_blocks([(0, 0), (0, 1), (1, 0)], ratios=(0.5, 0.2, 0.2), seed=42)
