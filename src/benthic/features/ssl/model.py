"""Convolutional autoencoder (CAE) and masked reconstruction loss.

Reference:
    - Shields, Pizarro & Williams (2020), "Towards Adaptive Benthic Habitat
      Mapping", ICRA 2020 (arXiv:2006.11453) — autoencoder latent representation.
    - docs/specs/02-features.md §M2b.3, §M2b.4.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn


def _init_module_with_generator(module: nn.Module, gen: torch.Generator) -> None:
    """Deterministically Kaiming-uniform initialize Conv/ConvTranspose/Linear layers via ``gen``."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            if isinstance(m, nn.Linear):
                fan_in = m.weight.shape[1]
            elif isinstance(m, nn.Conv2d):
                fan_in = m.weight.shape[1] * m.weight.shape[2] * m.weight.shape[3]
            else:
                # ConvTranspose2d weight shape: (in_c, out_c, kh, kw)
                fan_in = m.weight.shape[0] * m.weight.shape[2] * m.weight.shape[3]
            bound_w = math.sqrt(6.0 / ((1.0 + 5.0) * fan_in))
            bound_b = 1.0 / math.sqrt(fan_in)
            with torch.no_grad():
                m.weight.uniform_(-bound_w, bound_w, generator=gen)
                if m.bias is not None:
                    m.bias.uniform_(-bound_b, bound_b, generator=gen)


class ConvolutionalAutoencoder(nn.Module):
    """Symmetric strided-convolution autoencoder for 32x32 acoustic patches.

    Encoder: ``len(conv_channels)`` stride-2 Conv2d + ReLU blocks (32 -> 16 -> 8 -> 4)
    followed by a linear projection to ``latent_dim`` (no activation on latent).
    Decoder: mirror linear + ReLU followed by stride-2 ConvTranspose2d blocks (linear output).

    # Shields et al. 2020 (autoencoder latent representation)
    """

    def __init__(
        self,
        in_channels: int = 2,
        latent_dim: int = 32,
        conv_channels: Sequence[int] = (32, 64, 128),
        patch_px: int = 32,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}.")
        n_down = len(conv_channels)
        if n_down < 1:
            raise ValueError("conv_channels must be non-empty.")
        factor = 2**n_down
        if patch_px % factor != 0:
            raise ValueError(f"patch_px ({patch_px}) must be divisible by 2**{n_down} ({factor}).")

        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.conv_channels = tuple(int(c) for c in conv_channels)
        self.patch_px = int(patch_px)
        self.bottleneck_hw = patch_px // factor
        flat_dim = self.conv_channels[-1] * self.bottleneck_hw * self.bottleneck_hw

        enc_layers: list[nn.Module] = []
        prev_c = self.in_channels
        for out_c in self.conv_channels:
            enc_layers.append(nn.Conv2d(prev_c, out_c, kernel_size=4, stride=2, padding=1))
            enc_layers.append(nn.ReLU(inplace=True))
            prev_c = out_c
        self.encoder_conv = nn.Sequential(*enc_layers)
        self.encoder_fc = nn.Linear(flat_dim, self.latent_dim)

        self.decoder_fc = nn.Sequential(
            nn.Linear(self.latent_dim, flat_dim),
            nn.ReLU(inplace=True),
        )
        dec_layers: list[nn.Module] = []
        rev_channels = list(reversed(self.conv_channels))
        for idx, cur_c in enumerate(rev_channels):
            is_last = idx == len(rev_channels) - 1
            next_c = self.in_channels if is_last else rev_channels[idx + 1]
            dec_layers.append(nn.ConvTranspose2d(cur_c, next_c, kernel_size=4, stride=2, padding=1))
            if not is_last:
                dec_layers.append(nn.ReLU(inplace=True))
        self.decoder_conv = nn.Sequential(*dec_layers)

        if generator is not None:
            _init_module_with_generator(self, generator)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input patches ``(B, C, H, W)`` into linear latent vectors ``(B, latent_dim)``."""
        h = self.encoder_conv(x)
        h = torch.flatten(h, start_dim=1)
        return self.encoder_fc(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vectors ``(B, latent_dim)`` into reconstructed patches ``(B, C, H, W)``."""
        h = self.decoder_fc(z)
        h = h.view(z.shape[0], self.conv_channels[-1], self.bottleneck_hw, self.bottleneck_hw)
        return self.decoder_conv(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input patches ``(B, C, H, W)``."""
        return self.decode(self.encode(x))

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked MSE ``sum(m * (x - x_hat)^2) / sum(m)`` over all valid channels and pixels.

    ``mask`` has shape ``(B, 1, H, W)`` or ``(B, C, H, W)`` and broadcasts across channels.
    Invalid pixels contribute strictly zero regardless of ``pred`` values.
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred shape {pred.shape} != target shape {target.shape}.")
    m_bool = mask.to(dtype=torch.bool, device=pred.device).expand_as(pred)
    denom = m_bool.to(dtype=pred.dtype).sum()
    if float(denom.item()) <= 0.0:
        raise ValueError("Mask contains zero valid pixels; masked_mse_loss is undefined.")
    diff = torch.where(m_bool, pred - target, torch.zeros_like(pred))
    return (diff * diff).sum() / denom
