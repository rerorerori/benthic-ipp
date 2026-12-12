"""CLI entrypoint to generate M2a handcrafted features and run linear probe diagnostics.

Usage (from repo root):
    uv run python scripts/make_features.py --config configs/features.yaml
    uv run python scripts/make_features.py --config configs/features.yaml --probe
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio

from benthic.common.config import add_config_args, load_config
from benthic.features.stack import build_and_write_block_features, is_backscatter_band
from benthic.models.logistic import LogisticBaseline
from benthic.models.metrics import accuracy, ece, macro_f1, nll

LABEL_NODATA: int = 255


def _load_block_features_and_valid(
    block_dir: Path,
) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
    """Load ``features.tif`` (C, H, W) and ``feat_valid.tif`` (H, W) bool from ``block_dir``."""
    with rasterio.open(block_dir / "features.tif") as ds:
        arr = ds.read().astype(np.float64)
        names = tuple(str(d) for d in ds.descriptions)
    with rasterio.open(block_dir / "feat_valid.tif") as ds_v:
        fv = ds_v.read(1) == 1
    return arr, names, fv


def compute_per_class_feature_means(block_dir: Path, n_classes: int = 3) -> dict[str, Any]:
    """Compute per-class mean (and std) of every feature band over valid labeled pixels."""
    arr, names, fv = _load_block_features_and_valid(block_dir)
    with rasterio.open(block_dir / "label.tif") as ds_l:
        labels = ds_l.read(1)

    rows: list[dict[str, Any]] = []
    class_counts: dict[int, int] = {}
    for k in range(n_classes):
        class_counts[k] = int(np.sum(fv & (labels == k)))

    for idx, name in enumerate(names):
        band = arr[idx]
        entry: dict[str, Any] = {"band": name}
        for k in range(n_classes):
            mask_k = fv & (labels == k)
            vals = band[mask_k]
            entry[f"class_{k}_mean"] = float(np.mean(vals)) if vals.size > 0 else float("nan")
            entry[f"class_{k}_std"] = float(np.std(vals)) if vals.size > 0 else float("nan")
        rows.append(entry)

    return {"block": block_dir.name, "class_pixel_counts": class_counts, "per_band": rows}


def _extract_tile_centers(
    block_dir: Path,
    band_indices: list[int],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Extract feature matrix ``X`` and labels ``y`` at ``tiles_<block>.csv`` centers."""
    tiles_path = block_dir / f"tiles_{block_dir.name}.csv"
    df = pd.read_csv(tiles_path)
    arr, _names, fv = _load_block_features_and_valid(block_dir)

    rows = df["row"].to_numpy(dtype=np.int64)
    cols = df["col"].to_numpy(dtype=np.int64)
    keep = fv[rows, cols] & (df["label"].to_numpy(dtype=np.int64) != LABEL_NODATA)

    df_kept = df.loc[keep].reset_index(drop=True)
    r_k = df_kept["row"].to_numpy(dtype=np.int64)
    c_k = df_kept["col"].to_numpy(dtype=np.int64)
    x_mat = arr[band_indices][:, r_k, c_k].T  # (N, D_sel)
    y_vec = df_kept["label"].to_numpy(dtype=np.int64)
    return df_kept, x_mat, y_vec


def _eval_split(
    model: LogisticBaseline,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    n_classes: int,
    ece_bins: int,
) -> dict[str, float | int]:
    probs = model.predict_proba(x_eval)
    return {
        "n": int(y_eval.size),
        "acc": accuracy(probs, y_eval),
        "macro_f1": macro_f1(probs, y_eval, K=n_classes),
        "nll": nll(probs, y_eval),
        "ece": ece(probs, y_eval, n_bins=ece_bins),
    }


def run_linear_probe(config: dict[str, Any]) -> dict[str, Any]:
    """Run leak-free LogisticBaseline linear probes (all features & bathy-only)."""
    proc_dir = Path(config["processed_dir"])
    probe_cfg = config["linear_probe"]
    dev_dir = proc_dir / str(probe_cfg["dev_block"])
    test_dir = proc_dir / str(probe_cfg["test_block"])

    n_classes = int(probe_cfg["n_classes"])
    c_grid = [float(c) for c in probe_cfg["c_grid"]]
    max_iter = int(probe_cfg["max_iter"])
    ece_bins = int(probe_cfg["ece_bins"])
    seed = int(probe_cfg["seed"])

    with rasterio.open(dev_dir / "features.tif") as ds:
        band_names = [str(d) for d in ds.descriptions]

    variants: dict[str, list[int]] = {
        "all_features": list(range(len(band_names))),
        "bathy_only": [i for i, n in enumerate(band_names) if not is_backscatter_band(n)],
    }

    probe_results: dict[str, Any] = {}
    for var_name, band_idx in variants.items():
        dev_df, x_dev, y_dev = _extract_tile_centers(dev_dir, band_idx)
        _test_df, x_oob, y_oob = _extract_tile_centers(test_dir, band_idx)

        splits = dev_df["split"].to_numpy()
        m_tr = splits == "train"
        m_va = splits == "val"
        m_te = splits == "test"

        best_c: float | None = None
        best_val_nll = float("inf")
        best_model: LogisticBaseline | None = None
        val_sweep: list[dict[str, float]] = []

        for c_val in c_grid:
            clf = LogisticBaseline(
                n_classes=n_classes,
                C=c_val,
                max_iter=max_iter,
                seed=seed,
            ).fit(x_dev[m_tr], y_dev[m_tr])
            val_metrics = _eval_split(clf, x_dev[m_va], y_dev[m_va], n_classes, ece_bins)
            val_sweep.append({"C": c_val, "val_nll": float(val_metrics["nll"])})
            if float(val_metrics["nll"]) < best_val_nll:
                best_val_nll = float(val_metrics["nll"])
                best_c = c_val
                best_model = clf

        assert best_model is not None and best_c is not None
        probe_results[var_name] = {
            "n_features": len(band_idx),
            "feature_names": [band_names[i] for i in band_idx],
            "selected_C": best_c,
            "val_sweep": val_sweep,
            "hmb_val": _eval_split(best_model, x_dev[m_va], y_dev[m_va], n_classes, ece_bins),
            "hmb_test": _eval_split(best_model, x_dev[m_te], y_dev[m_te], n_classes, ece_bins),
            "bodega_test": _eval_split(best_model, x_oob, y_oob, n_classes, ece_bins),
        }

    return {
        "dev_block": dev_dir.name,
        "test_block": test_dir.name,
        "per_class_means_hmb": compute_per_class_feature_means(dev_dir, n_classes=n_classes),
        "probes": probe_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build M2a handcrafted terrain/BS features.")
    add_config_args(parser)
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip building features.tif and only run linear probe diagnostics.",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Run LogisticBaseline linear probe and per-class mean diagnostics after building.",
    )
    args = parser.parse_args()
    config = load_config(args.config, overrides=args.overrides)

    proc_dir = Path(config["processed_dir"])
    feat_cfg = config["features"]

    if not args.skip_build:
        for block_entry in config["blocks"]:
            block_name = str(block_entry["name"])
            block_dir = proc_dir / block_name
            meta = build_and_write_block_features(
                block_dir,
                radii_px=[int(r) for r in feat_cfg["radii_px"]],
                bpi_inner_radii_px=[int(r) for r in feat_cfg["bpi_inner_radii_px"]],
                min_valid_frac=float(feat_cfg["min_valid_frac"]),
                flat_grad_eps=float(feat_cfg["flat_grad_eps"]),
                border_chunk_px=int(feat_cfg["median_border_chunk_px"]),
                output_dtype=str(feat_cfg["output_dtype"]),
                compression=str(feat_cfg["compression"]),
            )
            print(
                f"[{block_name}] bands={meta['n_bands']} "
                f"feat_valid={meta['feat_valid_pixels']}/{meta['input_valid_pixels']} "
                f"({meta['feat_valid_retention_pct']:.2f}%) elapsed={meta['elapsed_s']:.2f}s"
            )

    if args.probe:
        summary = run_linear_probe(config)
        out_json = Path("results/m2a/linear_probe.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        print(f"Saved linear probe summary to {out_json}")
        for var_name, res in summary["probes"].items():
            print(f"=== {var_name} (D={res['n_features']}, best C={res['selected_C']}) ===")
            for split_key in ("hmb_val", "hmb_test", "bodega_test"):
                m = res[split_key]
                print(
                    f"  {split_key:11s} (n={m['n']:5d}): "
                    f"acc={m['acc']:.4f} macro_f1={m['macro_f1']:.4f} "
                    f"nll={m['nll']:.4f} ece={m['ece']:.4f}"
                )


if __name__ == "__main__":
    main()
