"""Self-supervised convolutional autoencoder (M2b) feature learning and evaluation."""

from __future__ import annotations

from benthic.features.ssl.augment import apply_d4, apply_d4_batch, inverse_d4
from benthic.features.ssl.model import ConvolutionalAutoencoder, masked_mse_loss
from benthic.features.ssl.patches import (
    compute_relief_scale,
    compute_split_candidate_mask,
    compute_valid_center_mask,
    extract_patch_batch,
)

__all__ = [
    "ConvolutionalAutoencoder",
    "apply_d4",
    "apply_d4_batch",
    "compute_relief_scale",
    "compute_split_candidate_mask",
    "compute_valid_center_mask",
    "extract_patch_batch",
    "inverse_d4",
    "masked_mse_loss",
]
