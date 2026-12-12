"""Synthetic benthic world generation and grid coordinate representation.

Coordinate convention (raster order, see docs/specs/04-ipp-sim.md Sec. 2):
    - Grid has shape ``(H, W)`` with square cells of side ``cell_m`` meters.
    - Cell ``(r, c)`` has center ``(x, y) = ((c + 0.5) * cell_m, (r + 0.5) * cell_m)``.
    - ``x`` increases rightwards along columns ``c`` in ``[0, W * cell_m]``.
    - ``y`` increases downwards along rows ``r`` in ``[0, H * cell_m]``.

Spatial Gaussian Random Field (GRF) covariance definition:
    We sample stationary isotropic Gaussian random fields via 2D FFT spectral
    synthesis on a padded grid (cropped to ``(H, W)`` to eliminate periodic
    wrap-around artifacts) using the squared-exponential (Gaussian) covariance:

        C(r) = exp(-r^2 / (2 * corr_len_m^2)),   r = sqrt(dx^2 + dy^2) [m]

    Its exact continuous 2D power spectral density (Fourier transform of C(r)) is:

        S(k_x, k_y) = 2 * pi * corr_len_m^2 * exp(-0.5 * corr_len_m^2 * (k_x^2 + k_y^2))

    where ``k_x = 2 * pi * f_x`` and ``k_y = 2 * pi * f_y`` (rad / m).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from benthic.common.seed import make_rng

IGNORE_LABEL: int = -1
DISK_LABEL_NODATA: int = 255
FORBIDDEN_FEATURE_BANDS: frozenset[str] = frozenset({"label", "bs_source"})
FFT_PAD_SIGMA_MULTIPLIER: float = 3.0
CLASS_SIGNAL_RADIUS: float = 1.25
SMOOTH_NOISE_WEIGHT: float = 0.5
WHITE_NOISE_WEIGHT: float = float(np.sqrt(1.0 - SMOOTH_NOISE_WEIGHT**2))
SMOOTH_NOISE_CORR_RATIO: float = 0.7
STD_FLOOR: float = 1e-12


@dataclass(frozen=True)
class World:
    """Grid-based benthic world with acoustic features and ground-truth labels.

    Attributes:
        labels: Integer class labels of shape ``(H, W)`` with ``IGNORE_LABEL`` (-1)
            for ignored/invalid pixels.
        features: Acoustic/terrain feature cube of shape ``(H, W, D)`` (float64).
        cell_m: Side length of each square raster cell in meters (``> 0``).
        valid: Boolean mask of shape ``(H, W)`` indicating valid seafloor cells.
        n_classes: Total number of habitat classes ``K``.
    """

    labels: np.ndarray
    features: np.ndarray
    cell_m: float
    valid: np.ndarray
    n_classes: int

    def __post_init__(self) -> None:
        if self.labels.ndim != 2:
            raise ValueError(f"labels must be 2D (H, W), got shape {self.labels.shape}.")
        if self.features.ndim != 3:
            raise ValueError(f"features must be 3D (H, W, D), got shape {self.features.shape}.")
        if self.valid.ndim != 2:
            raise ValueError(f"valid must be 2D (H, W), got shape {self.valid.shape}.")
        h, w = self.labels.shape
        if self.features.shape[:2] != (h, w) or self.valid.shape != (h, w):
            raise ValueError(
                f"Spatial shape mismatch: labels={self.labels.shape}, "
                f"features={self.features.shape}, valid={self.valid.shape}."
            )
        if self.cell_m <= 0.0:
            raise ValueError(f"cell_m must be positive, got {self.cell_m}.")
        if self.n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {self.n_classes}.")
        if not np.all(np.isfinite(self.features[self.valid])):
            raise ValueError("features contain NaN or infinite values on valid cells.")

    @property
    def height(self) -> int:
        return int(self.labels.shape[0])

    @property
    def width(self) -> int:
        return int(self.labels.shape[1])

    @property
    def n_features(self) -> int:
        return int(self.features.shape[2])

    @property
    def width_m(self) -> float:
        return float(self.width * self.cell_m)

    @property
    def height_m(self) -> float:
        return float(self.height * self.cell_m)

    @property
    def bounds_m(self) -> tuple[float, float, float, float]:
        """Return ``(x_min, x_max, y_min, y_max)`` in meters."""
        return (0.0, self.width_m, 0.0, self.height_m)

    def cell_center(self, row: int, col: int) -> tuple[float, float]:
        """Return ``(x, y)`` center in meters for raster cell ``(row, col)``."""
        return ((col + 0.5) * self.cell_m, (row + 0.5) * self.cell_m)

    def cell_center_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 1D arrays ``(xs (W,), ys (H,))`` of cell center coordinates in meters."""
        xs = (np.arange(self.width, dtype=np.float64) + 0.5) * self.cell_m
        ys = (np.arange(self.height, dtype=np.float64) + 0.5) * self.cell_m
        return xs, ys

    def clip_point(self, x: float, y: float) -> tuple[float, float]:
        """Clip ``(x, y)`` coordinates (meters) to lie inside the world bounds."""
        cx = float(np.clip(x, 0.0, self.width_m))
        cy = float(np.clip(y, 0.0, self.height_m))
        return cx, cy

    @classmethod
    def from_rasters(
        cls,
        block_dir: str | Path,
        window: tuple[int, int, int, int] | None = None,
        feature_bands: Sequence[str] | None = None,
        n_classes: int = 3,
    ) -> World:
        """Load a real-data World from aligned M1b/M2a block rasters.

        # docs/specs/05-experiments.md §2
        """
        if isinstance(window, (str, Path)):
            raise NotImplementedError(
                "Legacy multi-path World.from_rasters(bathy, features, label) is not "
                "supported; pass block_dir and window=(row0, col0, h, w)."
            )
        bdir = Path(block_dir)
        meta_path = bdir / "features_meta.json"
        with meta_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        available_bands: list[str] = [str(b) for b in meta["band_names"]]

        if feature_bands is None:
            selected_bands = list(available_bands)
        else:
            selected_bands = [str(b) for b in feature_bands]

        if not selected_bands:
            raise ValueError("feature_bands must be non-empty.")

        for band in selected_bands:
            if band in FORBIDDEN_FEATURE_BANDS:
                raise ValueError(f"Forbidden leakage band requested as feature: {band!r}.")
            if band not in available_bands:
                raise ValueError(
                    f"Unknown feature band {band!r}; available bands: {available_bands}."
                )

        band_indices = [available_bands.index(b) + 1 for b in selected_bands]
        rio_win = None
        if window is not None:
            row0, col0, h, w = (int(v) for v in window)
            if h < 1 or w < 1 or row0 < 0 or col0 < 0:
                raise ValueError(f"Invalid window {window}; expected non-negative (r0, c0, h, w).")
            rio_win = Window(col0, row0, w, h)

        with rasterio.open(bdir / "features.tif") as ds_f:
            cell_m = float(abs(ds_f.transform.a))
            feat_chw = ds_f.read(band_indices, window=rio_win).astype(np.float64)
        with rasterio.open(bdir / "feat_valid.tif") as ds_v:
            feat_valid = ds_v.read(1, window=rio_win) == 1
        with rasterio.open(bdir / "label.tif") as ds_l:
            raw_labels = ds_l.read(1, window=rio_win)

        features = np.moveaxis(feat_chw, 0, -1)  # (H, W, D)
        labels = np.where(
            raw_labels == DISK_LABEL_NODATA,
            IGNORE_LABEL,
            raw_labels.astype(np.int64),
        )
        valid = feat_valid & (labels != IGNORE_LABEL) & np.all(np.isfinite(features), axis=2)
        return cls(
            labels=labels,
            features=features,
            cell_m=cell_m,
            valid=valid,
            n_classes=int(n_classes),
        )


def _sample_gaussian_rf_fft(
    height: int,
    width: int,
    cell_m: float,
    corr_len_m: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a zero-mean, unit-variance 2D Gaussian random field via FFT.

    Covariance: ``C(r) = exp(-r^2 / (2 * corr_len_m^2))``.
    Spectral density: ``S(kx, ky) = 2 * pi * corr_len_m^2 * exp(-0.5 * corr_len_m^2 * k^2)``.

    # Spectral synthesis for stationary isotropic Gaussian fields
    """
    if corr_len_m <= 0.0:
        raise ValueError(f"corr_len_m must be positive, got {corr_len_m}.")

    pad_px = min(
        max(height, width),
        int(np.ceil(FFT_PAD_SIGMA_MULTIPLIER * corr_len_m / cell_m)),
    )
    h_pad = height + pad_px
    w_pad = width + pad_px

    fy = np.fft.fftfreq(h_pad, d=cell_m)
    fx = np.fft.rfftfreq(w_pad, d=cell_m)
    ky = 2.0 * np.pi * fy[:, None]
    kx = 2.0 * np.pi * fx[None, :]
    k2 = kx * kx + ky * ky

    psd = 2.0 * np.pi * (corr_len_m**2) * np.exp(-0.5 * (corr_len_m**2) * k2)
    amplitude = np.sqrt(psd)

    white = rng.standard_normal((h_pad, w_pad))
    spectrum = np.fft.rfft2(white) * amplitude
    field = np.fft.irfft2(spectrum, s=(h_pad, w_pad))[:height, :width]

    std = float(np.std(field))
    if std > STD_FLOOR:
        field = (field - float(np.mean(field))) / std
    return field.astype(np.float64, copy=False)


def _make_class_means(
    n_classes: int,
    n_features: int,
    rng: np.random.Generator,
    radius: float = CLASS_SIGNAL_RADIUS,
) -> np.ndarray:
    """Create well-separated class prototype vectors in ``R^D`` with random rotation.

    For ``D >= K - 1`` places class centers on a regular ``(K - 1)``-simplex embedded
    in ``R^D`` and applies a random orthogonal rotation so every feature carries signal.
    For ``D < K - 1`` spaces classes evenly along a circle (``D >= 2``) or line (``D == 1``).
    """
    if n_features == 1:
        means = np.linspace(-radius, radius, n_classes, dtype=np.float64)[:, None]
        return means

    if n_features >= n_classes - 1:
        # Regular simplex vertices via centered identity + QR orthonormal basis
        centered = np.eye(n_classes, dtype=np.float64) - (1.0 / n_classes)
        # Orthonormalize columns via SVD: first K-1 left singular vectors span the simplex
        u, _, _ = np.linalg.svd(centered, full_matrices=False)
        simplex = u[:, : n_classes - 1]
        # Scale each vertex to norm ``radius``
        row_norms = np.linalg.norm(simplex, axis=1, keepdims=True)
        simplex = radius * (simplex / np.maximum(row_norms, STD_FLOOR))
        embedded = np.zeros((n_classes, n_features), dtype=np.float64)
        embedded[:, : n_classes - 1] = simplex
    else:
        angles = np.linspace(0.0, 2.0 * np.pi, n_classes, endpoint=False)
        embedded = np.zeros((n_classes, n_features), dtype=np.float64)
        embedded[:, 0] = radius * np.cos(angles)
        embedded[:, 1] = radius * np.sin(angles)

    # Apply random orthogonal rotation in R^D so signal is distributed across all features
    rand_mat = rng.standard_normal((n_features, n_features))
    q_mat, _ = np.linalg.qr(rand_mat)
    return embedded @ q_mat


def make_synthetic_world(
    H: int,
    W: int,
    K: int,
    D: int,
    corr_len_m: float,
    class_props: Sequence[float],
    feature_noise: float,
    cell_m: float,
    seed: int,
) -> World:
    """Generate a spatially correlated synthetic benthic world (Spec 04, Sec. 2).

    Args:
        H: Grid height (rows).
        W: Grid width (columns).
        K: Number of benthic habitat classes (``>= 2``).
        D: Feature dimensionality (``>= 1``).
        corr_len_m: Spatial correlation length in meters for the Gaussian RF.
        class_props: Target class area proportions of length ``K`` (must sum to 1).
        feature_noise: Standard deviation of combined correlated + white feature noise.
        cell_m: Side length of each grid cell in meters.
        seed: Deterministic random seed.

    Returns:
        A :class:`World` instance with ``valid`` all ``True``.
    """
    if H < 2 or W < 2:
        raise ValueError(f"World dimensions must be >= 2, got H={H}, W={W}.")
    if K < 2:
        raise ValueError(f"K must be >= 2, got {K}.")
    if D < 1:
        raise ValueError(f"D must be >= 1, got {D}.")
    if feature_noise < 0.0:
        raise ValueError(f"feature_noise must be >= 0, got {feature_noise}.")

    props = np.asarray(class_props, dtype=np.float64)
    if props.shape != (K,):
        raise ValueError(f"class_props must have length K={K}, got shape {props.shape}.")
    if np.any(props <= 0.0) or not np.isclose(float(np.sum(props)), 1.0, atol=1e-6):
        raise ValueError(f"class_props must be strictly positive and sum to 1, got {class_props}.")

    rng = make_rng(seed)

    # 1) Latent spatial GRF -> quantile-thresholded K habitat classes
    latent = _sample_gaussian_rf_fft(
        height=H,
        width=W,
        cell_m=cell_m,
        corr_len_m=corr_len_m,
        rng=rng,
    )
    cum_props = np.cumsum(props)[:-1]
    thresholds = np.quantile(latent, cum_props)
    labels = np.digitize(latent, thresholds, right=False).astype(np.int64)
    labels = np.clip(labels, 0, K - 1)

    # 2) Informative but noisy features: class mean + smooth correlated noise + white noise
    class_means = _make_class_means(n_classes=K, n_features=D, rng=rng)
    features = class_means[labels].copy()

    if feature_noise > 0.0:
        smooth_corr_m = max(cell_m, corr_len_m * SMOOTH_NOISE_CORR_RATIO)
        smooth_noise = np.empty((H, W, D), dtype=np.float64)
        for dim in range(D):
            smooth_noise[:, :, dim] = _sample_gaussian_rf_fft(
                height=H,
                width=W,
                cell_m=cell_m,
                corr_len_m=smooth_corr_m,
                rng=rng,
            )
        white_noise = rng.standard_normal((H, W, D))
        features += feature_noise * (
            SMOOTH_NOISE_WEIGHT * smooth_noise + WHITE_NOISE_WEIGHT * white_noise
        )

    valid = np.ones((H, W), dtype=bool)
    return World(
        labels=labels,
        features=features,
        cell_m=float(cell_m),
        valid=valid,
        n_classes=int(K),
    )
