"""Visualization helpers for M2b SSL evaluation (PCA, NLL label curves, reconstructions).

All figures are saved at DPI tuned so each PNG stays well under 1 MB.

# docs/specs/02-features.md §M2b.7.7
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import rasterio
import torch
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from benthic.common.seed import make_rng  # noqa: E402
from benthic.features.ssl.model import ConvolutionalAutoencoder  # noqa: E402
from benthic.features.ssl.patches import (  # noqa: E402
    compute_split_candidate_mask,
    extract_patch_batch,
)

CLASS_LABELS: dict[int, str] = {0: "Sediment (0)", 1: "Mixed (1)", 2: "Rock (2)"}
CLASS_COLORS: dict[int, str] = {0: "#d9a05b", 1: "#4c9a7c", 2: "#3b528b"}
SET_COLORS: dict[str, str] = {
    "H": "#1f77b4",
    "Hb": "#17becf",
    "Z": "#d62728",
    "Zd": "#ff7f0e",
    "H+Z": "#2ca02c",
    "Z+d": "#9467bd",
    "Zd+d": "#8c564b",
}
SET_STYLES: dict[str, str] = {
    "H": "-",
    "Hb": "--",
    "Z": "-",
    "Zd": "--",
    "H+Z": "-.",
    "Z+d": ":",
    "Zd+d": ":",
}


def plot_latent_pca(
    dataset: dict[str, Any],
    out_path: str | Path,
    *,
    max_points: int = 4000,
    seed: int = 42,
) -> Path:
    """Plot 2D PCA projections of Z and Zd for HMB test and Bodega Head colored by class."""
    splits = dataset["splits"]
    rng = make_rng(seed)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5), dpi=130)
    for row_idx, (feat_key, title_prefix) in enumerate(
        [("Z", "Z (depth+bs)"), ("Zd", "Zd (depth)")]
    ):
        x_hmb = splits["hmb_test"]["X"][feat_key]
        y_hmb = splits["hmb_test"]["y"]
        x_bod = splits["bodega_test"]["X"][feat_key]
        y_bod = splits["bodega_test"]["y"]

        pca = PCA(n_components=2, random_state=seed)
        z_hmb = pca.fit_transform(x_hmb)
        z_bod = pca.transform(x_bod)
        evr = pca.explained_variance_ratio_ * 100.0

        for col_idx, (z_pts, y_pts, reg_title) in enumerate(
            [(z_hmb, y_hmb, "HMB Test (in-region)"), (z_bod, y_bod, "Bodega Head (out-of-region)")]
        ):
            ax = axes[row_idx, col_idx]
            if len(z_pts) > max_points:
                idx = rng.choice(len(z_pts), size=max_points, replace=False)
                z_plot, y_plot = z_pts[idx], y_pts[idx]
            else:
                z_plot, y_plot = z_pts, y_pts

            for cls_id in (0, 1, 2):
                m = y_plot == cls_id
                if np.any(m):
                    ax.scatter(
                        z_plot[m, 0],
                        z_plot[m, 1],
                        s=6,
                        alpha=0.45,
                        color=CLASS_COLORS[cls_id],
                        label=CLASS_LABELS[cls_id],
                        edgecolors="none",
                        rasterized=True,
                    )
            ax.set_title(f"{title_prefix} — {reg_title}", fontsize=10)
            ax.set_xlabel(f"PC1 ({evr[0]:.1f}% var)", fontsize=9)
            ax.set_ylabel(f"PC2 ({evr[1]:.1f}% var)", fontsize=9)
            ax.grid(alpha=0.25, linewidth=0.5)
            if row_idx == 0 and col_idx == 1:
                ax.legend(markerscale=2.5, fontsize=8, framealpha=0.9)

    fig.suptitle("M2b Latent Space 2D PCA (fit on HMB test; colored by habitat class)", fontsize=11)
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=130)
    plt.close(fig)
    return out_p


def plot_label_curve_nll(
    metrics_csv: str | Path,
    n_train_all: int,
    out_path: str | Path,
) -> Path:
    """Plot NLL vs labeled training set size (log x-axis) for logistic & ensemble across regions."""
    df = pd.read_csv(metrics_csv)
    df_nll = df[df["metric"] == "nll"].copy()
    df_nll["n_num"] = df_nll["n"].apply(lambda v: n_train_all if str(v) == "all" else int(v))

    models_present = [m for m in ("logistic", "ensemble") if m in set(df_nll["model"].unique())]
    n_rows = max(1, len(models_present))
    fig, axes = plt.subplots(n_rows, 2, figsize=(11.0, 4.2 * n_rows), dpi=130, squeeze=False)

    for r_idx, model_name in enumerate(models_present):
        sub_m = df_nll[df_nll["model"] == model_name]
        for c_idx, (region, reg_label) in enumerate(
            [("hmb_test", "HMB Test (in-region)"), ("bodega_test", "Bodega Head (out-of-region)")]
        ):
            ax = axes[r_idx, c_idx]
            sub_r = sub_m[sub_m["region"] == region]
            for feat_set in ("H", "Hb", "Z", "Zd", "H+Z", "Z+d", "Zd+d"):
                sub_f = sub_r[sub_r["feature_set"] == feat_set]
                if len(sub_f) == 0:
                    continue
                grp = sub_f.groupby("n_num")["value"].agg(["mean", "std"]).sort_index()
                xs = grp.index.to_numpy(dtype=np.float64)
                means = grp["mean"].to_numpy(dtype=np.float64)
                stds = np.nan_to_num(grp["std"].to_numpy(dtype=np.float64), nan=0.0)
                color = SET_COLORS.get(feat_set, "#333333")
                ls = SET_STYLES.get(feat_set, "-")
                ax.plot(
                    xs, means, marker="o", markersize=4, linestyle=ls, color=color, label=feat_set
                )
                if np.any(stds > 0):
                    ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.12)

            ax.set_xscale("log")
            ax.set_xticks([50, 200, 1000, n_train_all])
            ax.set_xticklabels(["50", "200", "1000", f"all\n({n_train_all})"], fontsize=8)
            ax.set_title(f"{model_name.capitalize()} — {reg_label}", fontsize=10)
            ax.set_xlabel("Labeled HMB train tiles (n)", fontsize=9)
            ax.set_ylabel("NLL (nats, lower is better)", fontsize=9)
            ax.grid(alpha=0.3, linewidth=0.5)
            if r_idx == 0 and c_idx == 1:
                ax.legend(fontsize=8, ncol=2, framealpha=0.9)

    fig.suptitle("M2b Label-Efficiency Curve: NLL (mean ± std over 10 seeds)", fontsize=11)
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=130)
    plt.close(fig)
    return out_p


def plot_recon_examples(
    hmb_dir: str | Path,
    ckpt_path: str | Path,
    out_path: str | Path,
    *,
    n_examples: int = 4,
    seed: int = 42,
) -> Path:
    """Plot HMB validation patches: input relief/bs, CAE reconstruction, and valid mask."""
    block_path = Path(hmb_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    variant = str(ckpt["variant"])
    patch_px = int(ckpt["patch_px"])
    max_invalid_frac = float(ckpt["max_invalid_frac"])
    relief_scale_m = float(ckpt["relief_scale_m"])

    model = ConvolutionalAutoencoder(
        in_channels=int(ckpt["in_channels"]),
        latent_dim=int(ckpt["latent_dim"]),
        conv_channels=tuple(int(c) for c in ckpt["conv_channels"]),
        patch_px=patch_px,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with rasterio.open(block_path / "bathy.tif") as ds_b:
        bathy = ds_b.read(1).astype(np.float32, copy=False)
    with rasterio.open(block_path / "bs.tif") as ds_s:
        bs = ds_s.read(1).astype(np.float32, copy=False)
    tiles_df = pd.read_csv(block_path / f"tiles_{block_path.name}.csv")

    val_mask = compute_split_candidate_mask(
        bathy, bs, tiles_df, split="val", patch_px=patch_px, max_invalid_frac=max_invalid_frac
    )
    val_rows, val_cols = np.nonzero(val_mask)
    rng = make_rng(seed)
    idx = rng.choice(len(val_rows), size=min(n_examples, len(val_rows)), replace=False)

    patches, masks = extract_patch_batch(
        bathy,
        bs,
        val_rows[idx],
        val_cols[idx],
        patch_px=patch_px,
        relief_scale_m=relief_scale_m,
        variant=variant,
    )
    with torch.inference_mode():
        recon = model(torch.from_numpy(patches)).numpy()

    n_cols = 5 if variant == "depth_bs" else 3
    fig, axes = plt.subplots(len(idx), n_cols, figsize=(2.4 * n_cols, 2.2 * len(idx)), dpi=130)
    col_titles = (
        ["Relief (in)", "Relief (recon)", "BS (in)", "BS (recon)", "Valid mask"]
        if variant == "depth_bs"
        else ["Relief (in)", "Relief (recon)", "Valid mask"]
    )

    for i in range(len(idx)):
        r_lim = max(float(np.max(np.abs(patches[i, 0]))), 0.5)
        axes[i, 0].imshow(patches[i, 0], cmap="terrain", vmin=-r_lim, vmax=r_lim)
        axes[i, 1].imshow(recon[i, 0], cmap="terrain", vmin=-r_lim, vmax=r_lim)
        if variant == "depth_bs":
            b_lim = max(float(np.max(np.abs(patches[i, 1]))), 0.5)
            axes[i, 2].imshow(patches[i, 1], cmap="gray", vmin=-b_lim, vmax=b_lim)
            axes[i, 3].imshow(recon[i, 1], cmap="gray", vmin=-b_lim, vmax=b_lim)
            axes[i, 4].imshow(masks[i, 0], cmap="Greens", vmin=0, vmax=1)
        else:
            axes[i, 2].imshow(masks[i, 0], cmap="Greens", vmin=0, vmax=1)

        for c in range(n_cols):
            axes[i, c].set_xticks([])
            axes[i, c].set_yticks([])
            if i == 0:
                axes[i, c].set_title(col_titles[c], fontsize=9)
        axes[i, 0].set_ylabel(f"val #{i + 1}", fontsize=8)

    fig.suptitle(f"M2b CAE ({variant}) — HMB Validation Patch Reconstructions", fontsize=11)
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=130)
    plt.close(fig)
    return out_p
