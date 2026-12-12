"""M2b feature evaluation protocol, M2a reproduction check, video control, and Holm stats.

Implements docs/specs/02-features.md §M2b.7.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy.stats import wilcoxon

from benthic.common.seed import make_rng
from benthic.features.stack import is_backscatter_band
from benthic.models.ensemble import DeepEnsemble
from benthic.models.logistic import LogisticBaseline
from benthic.models.metrics import accuracy, brier, ece, macro_f1, nll

LOGGER = logging.getLogger(__name__)

LABEL_NODATA: int = 255
ROCK_CLASS_ID: int = 2
FEATURE_SET_NAMES: tuple[str, ...] = ("H", "Hb", "Z", "Zd", "H+Z", "Z+d", "Zd+d")
METRIC_NAMES: tuple[str, ...] = ("acc", "macro_f1", "nll", "brier", "ece")
COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("Z_vs_H", "Z", "H"),
    ("Zd_vs_Hb", "Zd", "Hb"),
)

# Reference M2a table from docs/specs/02-features.md §M2b.1
M2A_REFERENCE: dict[tuple[str, str], dict[str, float]] = {
    ("H", "hmb_test"): {
        "C": 100.0,
        "n": 3061,
        "acc": 0.8406,
        "macro_f1": 0.7662,
        "nll": 0.3408,
        "ece": 0.0362,
    },
    ("H", "bodega_test"): {
        "C": 100.0,
        "n": 21052,
        "acc": 0.7804,
        "macro_f1": 0.6864,
        "nll": 0.5406,
        "ece": 0.0438,
    },
    ("Hb", "hmb_test"): {
        "C": 1.0,
        "n": 3061,
        "acc": 0.8314,
        "macro_f1": 0.7288,
        "nll": 0.4401,
        "ece": 0.0220,
    },
    ("Hb", "bodega_test"): {
        "C": 1.0,
        "n": 21052,
        "acc": 0.8124,
        "macro_f1": 0.7098,
        "nll": 0.5229,
        "ece": 0.0686,
    },
}

_TRAIN_PERM_SEED_OFFSET: int = 10_000
_VAL_PERM_SEED_OFFSET: int = 20_000
_MODEL_SEED_OFFSET: int = 30_000


def _load_block_rasters(
    block_dir: Path,
) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, rasterio.Affine]:
    """Load features.tif, ssl_depth_bs.tif, and ssl_depth.tif for a block."""
    with rasterio.open(block_dir / "features.tif") as ds_f:
        h_arr = ds_f.read().astype(np.float64)
        band_names = [str(d) for d in ds_f.descriptions]
        transform = ds_f.transform
    with rasterio.open(block_dir / "ssl_depth_bs.tif") as ds_z:
        z_arr = ds_z.read().astype(np.float64)
    with rasterio.open(block_dir / "ssl_depth.tif") as ds_zd:
        zd_arr = ds_zd.read().astype(np.float64)
    return h_arr, band_names, z_arr, zd_arr, transform


def _build_feature_sets_at_coords(
    h_arr: np.ndarray,
    band_names: list[str],
    z_arr: np.ndarray,
    zd_arr: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Sample all 7 feature sets at ``(rows, cols)`` and return ``(sets, common_finite)``."""
    bathy_idx = [i for i, name in enumerate(band_names) if not is_backscatter_band(name)]
    depth_idx = band_names.index("depth")

    x_h = h_arr[:, rows, cols].T  # (N, 17)
    x_hb = h_arr[bathy_idx][:, rows, cols].T  # (N, 10)
    x_z = z_arr[:, rows, cols].T  # (N, 32)
    x_zd = zd_arr[:, rows, cols].T  # (N, 32)
    x_depth = h_arr[depth_idx, rows, cols][:, None]  # (N, 1)

    sets: dict[str, np.ndarray] = {
        "H": x_h,
        "Hb": x_hb,
        "Z": x_z,
        "Zd": x_zd,
        "H+Z": np.concatenate([x_h, x_z], axis=1),
        "Z+d": np.concatenate([x_z, x_depth], axis=1),
        "Zd+d": np.concatenate([x_zd, x_depth], axis=1),
    }
    common_finite = np.ones(len(rows), dtype=bool)
    for arr in sets.values():
        common_finite &= np.all(np.isfinite(arr), axis=1)
    return sets, common_finite


def load_common_tile_dataset(
    proc_dir: Path,
    dev_block: str,
    test_block: str,
    block_m: float = 1000.0,
    res_m: float = 5.0,
) -> dict[str, Any]:
    """Load common-finite tile datasets and video control points for HMB and Bodega Head."""
    hmb_dir = proc_dir / dev_block
    bod_dir = proc_dir / test_block

    hmb_h, band_names, hmb_z, hmb_zd, hmb_tf = _load_block_rasters(hmb_dir)
    bod_h, _bod_names, bod_z, bod_zd, bod_tf = _load_block_rasters(bod_dir)

    # --- Tile datasets ---
    hmb_tiles = pd.read_csv(hmb_dir / f"tiles_{dev_block}.csv")
    hmb_r = hmb_tiles["row"].to_numpy(dtype=np.int64)
    hmb_c = hmb_tiles["col"].to_numpy(dtype=np.int64)
    hmb_y = hmb_tiles["label"].to_numpy(dtype=np.int64)
    hmb_sets_all, hmb_finite = _build_feature_sets_at_coords(
        hmb_h, band_names, hmb_z, hmb_zd, hmb_r, hmb_c
    )
    hmb_keep = hmb_finite & (hmb_y != LABEL_NODATA)

    excluded_counts: dict[str, dict[str, int]] = {}
    for sp in ("train", "val", "test"):
        sp_mask = hmb_tiles["split"].to_numpy() == sp
        n_tot = int(np.sum(sp_mask))
        n_kept = int(np.sum(sp_mask & hmb_keep))
        excluded_counts[f"hmb_{sp}"] = {
            "total": n_tot,
            "kept": n_kept,
            "excluded": n_tot - n_kept,
        }

    bod_tiles = pd.read_csv(bod_dir / f"tiles_{test_block}.csv")
    bod_r = bod_tiles["row"].to_numpy(dtype=np.int64)
    bod_c = bod_tiles["col"].to_numpy(dtype=np.int64)
    bod_y = bod_tiles["label"].to_numpy(dtype=np.int64)
    bod_sets_all, bod_finite = _build_feature_sets_at_coords(
        bod_h, band_names, bod_z, bod_zd, bod_r, bod_c
    )
    bod_keep = bod_finite & (bod_y != LABEL_NODATA)
    excluded_counts["bodega_test"] = {
        "total": int(len(bod_tiles)),
        "kept": int(np.sum(bod_keep)),
        "excluded": int(len(bod_tiles) - np.sum(bod_keep)),
    }

    hmb_splits = hmb_tiles["split"].to_numpy()[hmb_keep]
    hmb_y_kept = hmb_y[hmb_keep]
    bod_y_kept = bod_y[bod_keep]

    splits_data: dict[str, dict[str, Any]] = {}
    for sp in ("train", "val", "test"):
        m = hmb_splits == sp
        splits_data[f"hmb_{sp}"] = {
            "X": {k: v[hmb_keep][m] for k, v in hmb_sets_all.items()},
            "y": hmb_y_kept[m],
        }
    splits_data["bodega_test"] = {
        "X": {k: v[bod_keep] for k, v in bod_sets_all.items()},
        "y": bod_y_kept,
    }

    # --- Video control datasets (§M2b.7.4) ---
    block_px = int(round(block_m / res_m))
    hmb_test_tiles = hmb_tiles[hmb_tiles["split"] == "test"]
    hmb_test_blocks: set[tuple[int, int]] = set(
        zip(
            (hmb_test_tiles["row"].to_numpy(dtype=np.int64) // block_px).tolist(),
            (hmb_test_tiles["col"].to_numpy(dtype=np.int64) // block_px).tolist(),
            strict=True,
        )
    )

    video_data: dict[str, dict[str, Any]] = {}
    for region_key, b_dir, h_a, z_a, zd_a, tf, restrict_blocks in (
        ("hmb_test", hmb_dir, hmb_h, hmb_z, hmb_zd, hmb_tf, hmb_test_blocks),
        ("bodega_test", bod_dir, bod_h, bod_z, bod_zd, bod_tf, None),
    ):
        vdf = pd.read_csv(b_dir / "video_obs.csv")
        vdf = vdf[vdf["video_class"] >= 0].reset_index(drop=True)
        vr, vc = rowcol(
            tf, vdf["x"].to_numpy(dtype=np.float64), vdf["y"].to_numpy(dtype=np.float64)
        )
        vr_arr = np.asarray(vr, dtype=np.int64)
        vc_arr = np.asarray(vc, dtype=np.int64)
        height, width = h_a.shape[1], h_a.shape[2]
        in_bounds = (vr_arr >= 0) & (vr_arr < height) & (vc_arr >= 0) & (vc_arr < width)
        if restrict_blocks is not None:
            in_test_blk = np.array(
                [
                    (int(r) // block_px, int(c) // block_px) in restrict_blocks
                    for r, c in zip(vr_arr.tolist(), vc_arr.tolist(), strict=True)
                ],
                dtype=bool,
            )
            valid_idx = in_bounds & in_test_blk
        else:
            valid_idx = in_bounds

        vr_sel = vr_arr[valid_idx]
        vc_sel = vc_arr[valid_idx]
        vy_sel = vdf["video_class"].to_numpy(dtype=np.int64)[valid_idx]
        v_sets, v_fin = _build_feature_sets_at_coords(h_a, band_names, z_a, zd_a, vr_sel, vc_sel)
        video_data[region_key] = {
            "X": {k: v[v_fin] for k, v in v_sets.items()},
            "y": vy_sel[v_fin],
            "n_points": int(np.sum(v_fin)),
        }

    return {
        "splits": splits_data,
        "video": video_data,
        "excluded_counts": excluded_counts,
        "band_names": band_names,
    }


def compute_classification_metrics(
    probs: np.ndarray,
    y: np.ndarray,
    *,
    n_classes: int = 3,
    ece_bins: int = 15,
) -> dict[str, float]:
    """Compute ACC, macro F1, NLL, Brier, and ECE."""
    return {
        "acc": accuracy(probs, y),
        "macro_f1": macro_f1(probs, y, K=n_classes),
        "nll": nll(probs, y),
        "brier": brier(probs, y),
        "ece": ece(probs, y, n_bins=ece_bins),
    }


def compute_video_metrics(probs: np.ndarray, y_video: np.ndarray) -> dict[str, float]:
    """Compute 3-class accuracy and binary rock-vs-non-rock accuracy on video points."""
    preds = np.argmax(probs, axis=1)
    acc_3 = float(np.mean(preds == y_video))
    acc_rock = float(np.mean((preds == ROCK_CLASS_ID) == (y_video == ROCK_CLASS_ID)))
    return {"video_acc_3class": acc_3, "video_acc_rock": acc_rock}


def run_m2a_reproduction_check(
    dataset: dict[str, Any],
    *,
    old_c_grid: list[float],
    n_classes: int = 3,
    max_iter: int = 500,
    ece_bins: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify M2a linear probe reproduction (§M2b.7.6) on H and Hb with old C grid."""
    splits = dataset["splits"]
    results: dict[str, Any] = {"all_matched": True, "rows": []}

    for feat_set in ("H", "Hb"):
        x_tr = splits["hmb_train"]["X"][feat_set]
        y_tr = splits["hmb_train"]["y"]
        x_va = splits["hmb_val"]["X"][feat_set]
        y_va = splits["hmb_val"]["y"]

        best_c = old_c_grid[0]
        best_val_nll = float("inf")
        best_clf: LogisticBaseline | None = None
        for c_val in old_c_grid:
            clf = LogisticBaseline(n_classes=n_classes, C=c_val, max_iter=max_iter, seed=seed).fit(
                x_tr, y_tr
            )
            val_nll = nll(clf.predict_proba(x_va), y_va)
            if val_nll < best_val_nll:
                best_val_nll = val_nll
                best_c = c_val
                best_clf = clf

        assert best_clf is not None
        for region in ("hmb_test", "bodega_test"):
            x_te = splits[region]["X"][feat_set]
            y_te = splits[region]["y"]
            m = compute_classification_metrics(
                best_clf.predict_proba(x_te), y_te, n_classes=n_classes, ece_bins=ece_bins
            )
            ref = M2A_REFERENCE[(feat_set, region)]
            diffs = {k: abs(round(m[k], 4) - ref[k]) for k in ("acc", "macro_f1", "nll", "ece")}
            matched = (
                abs(best_c - ref["C"]) < 1e-12
                and len(y_te) == int(ref["n"])
                and all(d <= 1e-4 + 1e-12 for d in diffs.values())
            )
            if not matched:
                results["all_matched"] = False
            results["rows"].append(
                {
                    "feature_set": feat_set,
                    "region": region,
                    "selected_C": best_c,
                    "ref_C": ref["C"],
                    "n": int(len(y_te)),
                    "ref_n": int(ref["n"]),
                    "metrics": m,
                    "ref": ref,
                    "matched": matched,
                }
            )
    return results


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Exact manual Holm-Bonferroni step-down p-value adjustment (NaNs preserved)."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(p_arr, np.nan)
    valid_idx = np.where(np.isfinite(p_arr))[0]
    m = len(valid_idx)
    if m == 0:
        return out

    p_valid = p_arr[valid_idx]
    order = np.argsort(p_valid, kind="mergesort")
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, pos in enumerate(order):
        scaled = (m - rank) * p_valid[pos]
        running_max = max(running_max, scaled)
        adj[pos] = min(1.0, running_max)
    out[valid_idx] = adj
    return out


def compute_wilcoxon_holm_stats(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Compute paired two-sided Wilcoxon + Holm-Bonferroni stats per (model, metric) family.

    # docs/specs/02-features.md §M2b.7.5
    """
    rows: list[dict[str, Any]] = []
    models = sorted(metrics_df["model"].unique().tolist())

    for model_name in models:
        sub_m = metrics_df[metrics_df["model"] == model_name]
        # Logistic at n='all' is deterministic (std=0) -> excluded from Wilcoxon (§M2b.7.3)
        n_vals = sorted(
            sub_m["n"].unique().tolist(),
            key=lambda v: (1, 0) if str(v) == "all" else (0, int(v)),
        )
        if model_name == "logistic":
            n_vals = [v for v in n_vals if str(v) != "all"]

        for metric_name in METRIC_NAMES:
            family_rows: list[dict[str, Any]] = []
            for comp_name, set_a, set_b in COMPARISONS:
                for n_val in n_vals:
                    for region in ("hmb_test", "bodega_test"):
                        df_a = sub_m[
                            (sub_m["feature_set"] == set_a)
                            & (sub_m["n"].astype(str) == str(n_val))
                            & (sub_m["region"] == region)
                            & (sub_m["metric"] == metric_name)
                        ].set_index("seed")["value"]
                        df_b = sub_m[
                            (sub_m["feature_set"] == set_b)
                            & (sub_m["n"].astype(str) == str(n_val))
                            & (sub_m["region"] == region)
                            & (sub_m["metric"] == metric_name)
                        ].set_index("seed")["value"]
                        common_seeds = sorted(set(df_a.index).intersection(set(df_b.index)))
                        n_pairs = len(common_seeds)
                        if n_pairs == 0:
                            continue
                        diffs = df_a.loc[common_seeds].to_numpy(dtype=np.float64) - df_b.loc[
                            common_seeds
                        ].to_numpy(dtype=np.float64)
                        mean_diff = float(np.mean(diffs))
                        median_diff = float(np.median(diffs))
                        if np.all(diffs == 0.0):
                            p_raw = float("nan")
                        else:
                            res = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
                            p_raw = float(res.pvalue)
                        family_rows.append(
                            {
                                "model": model_name,
                                "metric": metric_name,
                                "comparison": comp_name,
                                "n": str(n_val),
                                "region": region,
                                "mean_diff": mean_diff,
                                "median_diff": median_diff,
                                "p_raw": p_raw,
                                "p_holm": float("nan"),
                                "n_pairs": n_pairs,
                            }
                        )

            if family_rows:
                p_raw_arr = np.array([r["p_raw"] for r in family_rows], dtype=np.float64)
                p_holm_arr = holm_bonferroni(p_raw_arr)
                for r, ph in zip(family_rows, p_holm_arr.tolist(), strict=True):
                    r["p_holm"] = ph
                rows.extend(family_rows)

    return pd.DataFrame(rows)


def _load_completed_keys(csv_path: Path) -> set[tuple[str, str, str, int]]:
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return set()
    return set(
        zip(
            df["feature_set"].astype(str).tolist(),
            df["model"].astype(str).tolist(),
            df["n"].astype(str).tolist(),
            df["seed"].astype(int).tolist(),
            strict=True,
        )
    )


def _append_rows_csv(csv_path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    write_header = not csv_path.exists()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def run_feature_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    """Execute the full M2b evaluation protocol with resume support."""
    proc_dir = Path(config["processed_dir"])
    dev_block = str(config["dev_block"])
    test_block = str(config["test_block"])
    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    n_classes = int(config["n_classes"])
    ece_bins = int(config["ece_bins"])
    seeds = [int(s) for s in config["seeds"]]
    n_values = [str(v) for v in config["n_values"]]
    feature_sets = [str(s) for s in config.get("feature_sets", FEATURE_SET_NAMES)]

    dataset = load_common_tile_dataset(
        proc_dir,
        dev_block,
        test_block,
        block_m=float(config.get("block_m", 1000.0)),
        res_m=float(config.get("res_m", 5.0)),
    )

    # Step 1: M2a reproduction check (§M2b.7.6)
    repro = run_m2a_reproduction_check(
        dataset,
        old_c_grid=[float(c) for c in config["m2a_repro"]["old_c_grid"]],
        n_classes=n_classes,
        max_iter=int(config["logistic"]["max_iter"]),
        ece_bins=ece_bins,
        seed=int(config["m2a_repro"]["seed"]),
    )
    with (out_dir / "m2a_repro.json").open("w", encoding="utf-8") as fh:
        json.dump(repro, fh, indent=2)
    if not repro["all_matched"]:
        raise RuntimeError(
            f"M2a reproduction check FAILED! See {out_dir / 'm2a_repro.json'} for details."
        )
    print("M2a reproduction check PASSED (H and Hb match M2a table to 4 decimals).", flush=True)

    # Pre-generate nested permutations per seed (identical across all feature sets)
    splits = dataset["splits"]
    video = dataset["video"]
    n_train_total = len(splits["hmb_train"]["y"])
    n_val_total = len(splits["hmb_val"]["y"])

    train_perms: dict[int, np.ndarray] = {
        s: make_rng(s + _TRAIN_PERM_SEED_OFFSET).permutation(n_train_total) for s in seeds
    }
    val_perms: dict[int, np.ndarray] = {
        s: make_rng(s + _VAL_PERM_SEED_OFFSET).permutation(n_val_total) for s in seeds
    }

    # Count missing-class subsamples for reporting (§M2b.7.3)
    y_train_all = splits["hmb_train"]["y"]
    missing_class_counts: dict[str, int] = {}
    for n_str in n_values:
        if n_str == "all":
            missing_class_counts[n_str] = 0
            continue
        n_int = int(n_str)
        n_miss = sum(
            1 for s in seeds if len(np.unique(y_train_all[train_perms[s][:n_int]])) < n_classes
        )
        missing_class_counts[n_str] = n_miss

    metrics_csv = out_dir / "metrics.csv"
    video_csv = out_dir / "video.csv"
    metrics_fields = ["feature_set", "model", "n", "seed", "region", "metric", "value", "C_or_wd"]
    video_fields = ["feature_set", "model", "n", "seed", "region", "metric", "value", "n_points"]
    done_keys = _load_completed_keys(metrics_csv)

    # --- Model 1: LogisticBaseline ---
    if config["logistic"].get("enabled", True):
        c_grid = [float(c) for c in config["logistic"]["c_grid"]]
        max_iter = int(config["logistic"]["max_iter"])

        for feat_set in feature_sets:
            x_tr_all = splits["hmb_train"]["X"][feat_set]
            x_va_all = splits["hmb_val"]["X"][feat_set]
            y_va_all = splits["hmb_val"]["y"]

            for n_str in n_values:
                run_seeds = [seeds[0]] if n_str == "all" else seeds
                for s in run_seeds:
                    key = (feat_set, "logistic", n_str, s)
                    if key in done_keys:
                        continue

                    if n_str == "all":
                        tr_idx = np.arange(n_train_total)
                        va_idx = np.arange(n_val_total)
                    else:
                        n_int = int(n_str)
                        tr_idx = train_perms[s][:n_int]
                        va_idx = val_perms[s][: min(n_int, n_val_total)]

                    x_tr, y_tr = x_tr_all[tr_idx], y_train_all[tr_idx]
                    x_va, y_va = x_va_all[va_idx], y_va_all[va_idx]

                    best_c = c_grid[0]
                    best_val_nll = float("inf")
                    best_clf: LogisticBaseline | None = None
                    for c_val in c_grid:
                        clf = LogisticBaseline(
                            n_classes=n_classes,
                            C=c_val,
                            max_iter=max_iter,
                            seed=s + _MODEL_SEED_OFFSET,
                        ).fit(x_tr, y_tr)
                        v_nll = nll(clf.predict_proba(x_va), y_va)
                        if v_nll < best_val_nll:
                            best_val_nll = v_nll
                            best_c = c_val
                            best_clf = clf
                    assert best_clf is not None

                    m_rows: list[dict[str, Any]] = []
                    v_rows: list[dict[str, Any]] = []
                    for region in ("hmb_test", "bodega_test"):
                        probs = best_clf.predict_proba(splits[region]["X"][feat_set])
                        m_dict = compute_classification_metrics(
                            probs, splits[region]["y"], n_classes=n_classes, ece_bins=ece_bins
                        )
                        for m_name, m_val in m_dict.items():
                            m_rows.append(
                                {
                                    "feature_set": feat_set,
                                    "model": "logistic",
                                    "n": n_str,
                                    "seed": s,
                                    "region": region,
                                    "metric": m_name,
                                    "value": f"{m_val:.8f}",
                                    "C_or_wd": best_c,
                                }
                            )
                        v_probs = best_clf.predict_proba(video[region]["X"][feat_set])
                        v_dict = compute_video_metrics(v_probs, video[region]["y"])
                        for vm_name, vm_val in v_dict.items():
                            v_rows.append(
                                {
                                    "feature_set": feat_set,
                                    "model": "logistic",
                                    "n": n_str,
                                    "seed": s,
                                    "region": region,
                                    "metric": vm_name,
                                    "value": f"{vm_val:.8f}",
                                    "n_points": video[region]["n_points"],
                                }
                            )
                    _append_rows_csv(metrics_csv, metrics_fields, m_rows)
                    _append_rows_csv(video_csv, video_fields, v_rows)
                    done_keys.add(key)

            print(f"[eval:logistic] finished feature_set={feat_set}", flush=True)

    # --- Model 2: DeepEnsemble ---
    if config["ensemble"].get("enabled", True):
        ens_cfg = config["ensemble"]
        wd_grid = [float(w) for w in ens_cfg["wd_grid"]]
        ens_n_values = [str(v) for v in ens_cfg.get("n_values", n_values)]
        ens_feature_sets = [str(s) for s in ens_cfg.get("feature_sets", feature_sets)]
        wd_select_per_seed = bool(ens_cfg.get("wd_select_per_seed", False))
        ens_device = str(ens_cfg.get("device", "cpu"))
        selected_wd_cache: dict[tuple[str, str], float] = {}

        for feat_set in ens_feature_sets:
            x_tr_all = splits["hmb_train"]["X"][feat_set]
            x_va_all = splits["hmb_val"]["X"][feat_set]
            y_va_all = splits["hmb_val"]["y"]

            for n_str in ens_n_values:
                if all((feat_set, "ensemble", n_str, s) in done_keys for s in seeds):
                    continue
                # If not selecting per seed, pick weight_decay once on seed 0's val budget
                if not wd_select_per_seed and (feat_set, n_str) not in selected_wd_cache:
                    s0 = seeds[0]
                    if n_str == "all":
                        tr0 = np.arange(n_train_total)
                        va0 = np.arange(n_val_total)
                    else:
                        n_int = int(n_str)
                        tr0 = train_perms[s0][:n_int]
                        va0 = val_perms[s0][: min(n_int, n_val_total)]
                    best_wd = wd_grid[0]
                    best_vnll = float("inf")
                    for wd in wd_grid:
                        ens = DeepEnsemble(
                            n_classes=n_classes,
                            n_members=int(ens_cfg["n_members"]),
                            hidden_dims=tuple(int(h) for h in ens_cfg["hidden_dims"]),
                            epochs=int(ens_cfg["epochs"]),
                            lr=float(ens_cfg["lr"]),
                            weight_decay=wd,
                            train_batch_size=int(ens_cfg["train_batch_size"]),
                            batch_size=int(ens_cfg["batch_size"]),
                            device=ens_device,
                            seed=s0 + _MODEL_SEED_OFFSET,
                        ).fit(x_tr_all[tr0], y_train_all[tr0])
                        vnll = nll(ens.predict_proba(x_va_all[va0]), y_va_all[va0])
                        if vnll < best_vnll:
                            best_vnll = vnll
                            best_wd = wd
                    selected_wd_cache[(feat_set, n_str)] = best_wd
                    print(
                        f"[eval:ensemble] selected wd={best_wd} for ({feat_set}, n={n_str}) "
                        f"val_nll={best_vnll:.4f}",
                        flush=True,
                    )

                for s in seeds:
                    key = (feat_set, "ensemble", n_str, s)
                    if key in done_keys:
                        continue

                    if n_str == "all":
                        tr_idx = np.arange(n_train_total)
                        va_idx = np.arange(n_val_total)
                    else:
                        n_int = int(n_str)
                        tr_idx = train_perms[s][:n_int]
                        va_idx = val_perms[s][: min(n_int, n_val_total)]

                    x_tr, y_tr = x_tr_all[tr_idx], y_train_all[tr_idx]
                    x_va, y_va = x_va_all[va_idx], y_va_all[va_idx]

                    if wd_select_per_seed:
                        best_wd = wd_grid[0]
                        best_vnll = float("inf")
                        best_ens: DeepEnsemble | None = None
                        for wd in wd_grid:
                            ens = DeepEnsemble(
                                n_classes=n_classes,
                                n_members=int(ens_cfg["n_members"]),
                                hidden_dims=tuple(int(h) for h in ens_cfg["hidden_dims"]),
                                epochs=int(ens_cfg["epochs"]),
                                lr=float(ens_cfg["lr"]),
                                weight_decay=wd,
                                train_batch_size=int(ens_cfg["train_batch_size"]),
                                batch_size=int(ens_cfg["batch_size"]),
                                device=ens_device,
                                seed=s + _MODEL_SEED_OFFSET,
                            ).fit(x_tr, y_tr)
                            vnll = nll(ens.predict_proba(x_va), y_va)
                            if vnll < best_vnll:
                                best_vnll = vnll
                                best_wd = wd
                                best_ens = ens
                        assert best_ens is not None
                    else:
                        best_wd = selected_wd_cache[(feat_set, n_str)]
                        best_ens = DeepEnsemble(
                            n_classes=n_classes,
                            n_members=int(ens_cfg["n_members"]),
                            hidden_dims=tuple(int(h) for h in ens_cfg["hidden_dims"]),
                            epochs=int(ens_cfg["epochs"]),
                            lr=float(ens_cfg["lr"]),
                            weight_decay=best_wd,
                            train_batch_size=int(ens_cfg["train_batch_size"]),
                            batch_size=int(ens_cfg["batch_size"]),
                            device=ens_device,
                            seed=s + _MODEL_SEED_OFFSET,
                        ).fit(x_tr, y_tr)

                    m_rows = []
                    v_rows = []
                    for region in ("hmb_test", "bodega_test"):
                        probs = best_ens.predict_proba(splits[region]["X"][feat_set])
                        m_dict = compute_classification_metrics(
                            probs, splits[region]["y"], n_classes=n_classes, ece_bins=ece_bins
                        )
                        for m_name, m_val in m_dict.items():
                            m_rows.append(
                                {
                                    "feature_set": feat_set,
                                    "model": "ensemble",
                                    "n": n_str,
                                    "seed": s,
                                    "region": region,
                                    "metric": m_name,
                                    "value": f"{m_val:.8f}",
                                    "C_or_wd": best_wd,
                                }
                            )
                        v_probs = best_ens.predict_proba(video[region]["X"][feat_set])
                        v_dict = compute_video_metrics(v_probs, video[region]["y"])
                        for vm_name, vm_val in v_dict.items():
                            v_rows.append(
                                {
                                    "feature_set": feat_set,
                                    "model": "ensemble",
                                    "n": n_str,
                                    "seed": s,
                                    "region": region,
                                    "metric": vm_name,
                                    "value": f"{vm_val:.8f}",
                                    "n_points": video[region]["n_points"],
                                }
                            )
                    _append_rows_csv(metrics_csv, metrics_fields, m_rows)
                    _append_rows_csv(video_csv, video_fields, v_rows)
                    done_keys.add(key)

            print(f"[eval:ensemble] finished feature_set={feat_set}", flush=True)

    # Compute Wilcoxon + Holm statistics
    metrics_df = pd.read_csv(metrics_csv)
    stats_df = compute_wilcoxon_holm_stats(metrics_df)
    stats_df.to_csv(out_dir / "stats.csv", index=False)

    summary = {
        "excluded_counts": dataset["excluded_counts"],
        "video_points": {k: v["n_points"] for k, v in video.items()},
        "missing_class_subsamples": missing_class_counts,
        "m2a_repro_matched": repro["all_matched"],
        "n_metric_rows": int(len(metrics_df)),
        "n_stat_rows": int(len(stats_df)),
    }
    with (out_dir / "eval_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary
