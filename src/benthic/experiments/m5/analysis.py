"""Pre-registered statistical analysis, window aggregation, and video control for M5.

# docs/specs/05-experiments.md §5, §7
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from scipy.stats import wilcoxon

from benthic.common.seed import make_rng
from benthic.experiments.m5.models import make_model
from benthic.ipp.world import World

ADAPTIVE_STRATEGIES: tuple[str, ...] = (
    "entropy_greedy",
    "bald_greedy",
    "thesis_hybrid",
    "random",
)
ROCK_CLASS_ID: int = 2
DIST_MATCH_ATOL: float = 1e-6


def aggregate_window_means(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    value_cols: Sequence[str],
) -> pd.DataFrame:
    """Average per-seed metrics into window-level means (window = unit of analysis)."""
    return df.groupby(list(group_cols), as_index=False)[list(value_cols)].mean()


def paired_wilcoxon_exact(diffs: np.ndarray) -> float:
    """Two-sided exact Wilcoxon signed-rank p-value (returns NaN if all diffs are zero)."""
    d = np.asarray(diffs, dtype=np.float64)
    if d.size == 0 or np.all(d == 0.0):
        return float("nan")
    res = wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="exact")
    return float(res.pvalue)


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Manual Holm-Bonferroni step-down adjustment (NaNs preserved, capped at 1.0)."""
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


def bootstrap_ci(
    values: np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap CI for the mean of ``values``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = make_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, 0.5 * alpha))
    hi = float(np.quantile(means, 1.0 - 0.5 * alpha))
    return (lo, hi)


def collect_run_summaries(
    runs_dir: Path,
    windows_df: pd.DataFrame,
    *,
    models: Sequence[str],
    budgets_m: Sequence[float],
    seeds: Sequence[int],
) -> pd.DataFrame:
    """Collect per-(model, block, window_id, strategy, budget_m, seed) metrics from curve.csv.

    For adaptive strategies, reads ``dist_m == budget_m`` from the single ``B_max`` run.
    For lawnmower, reads the final row of ``lawnmower_B<budget>_seed<k>/curve.csv``.
    """
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    b_max = max(float(b) for b in budgets_m)
    rows: list[dict[str, Any]] = []

    for model_name in models:
        for wrow in eval_wins.itertuples(index=False):
            blk = str(wrow.block)
            wid = str(wrow.window_id)
            w_dir = runs_dir / model_name / blk / wid
            if not w_dir.exists():
                continue

            # Lawnmower: separate run per budget
            for b in budgets_m:
                b_int = int(round(float(b)))
                for s in seeds:
                    cpath = w_dir / f"lawnmower_B{b_int}_seed{s}" / "curve.csv"
                    if not cpath.exists():
                        continue
                    cdf = pd.read_csv(cpath)
                    last = cdf.iloc[-1]
                    auc_nll = float(np.trapezoid(cdf["nll"].to_numpy(), cdf["dist_m"].to_numpy()))
                    rows.append(
                        {
                            "model": model_name,
                            "block": blk,
                            "window_id": wid,
                            "strategy": "lawnmower",
                            "budget_m": b_int,
                            "seed": int(s),
                            "dist_m": float(last["dist_m"]),
                            "n_obs": int(last["n_obs"]),
                            "acc": float(last["acc"]),
                            "macro_f1": float(last["macro_f1"]),
                            "nll": float(last["nll"]),
                            "brier": float(last["brier"]),
                            "ece": float(last["ece"]),
                            "acc_unobs": float(last["acc_unobs"]),
                            "macro_f1_unobs": float(last["macro_f1_unobs"]),
                            "nll_unobs": float(last["nll_unobs"]),
                            "brier_unobs": float(last["brier_unobs"]),
                            "ece_unobs": float(last["ece_unobs"]),
                            "auc_nll": auc_nll
                            if abs(float(b) - b_max) < DIST_MATCH_ATOL
                            else np.nan,
                        }
                    )

            # Adaptive strategies: single B_max run, read at each budget_m
            for strat in ADAPTIVE_STRATEGIES:
                for s in seeds:
                    cpath = w_dir / f"{strat}_seed{s}" / "curve.csv"
                    if not cpath.exists():
                        continue
                    cdf = pd.read_csv(cpath)
                    dists = cdf["dist_m"].to_numpy(dtype=np.float64)
                    auc_nll = float(np.trapezoid(cdf["nll"].to_numpy(), dists))
                    for b in budgets_m:
                        b_int = int(round(float(b)))
                        matches = np.where(np.isclose(dists, float(b), atol=DIST_MATCH_ATOL))[0]
                        if matches.size == 0:
                            continue
                        rec = cdf.iloc[int(matches[0])]
                        rows.append(
                            {
                                "model": model_name,
                                "block": blk,
                                "window_id": wid,
                                "strategy": strat,
                                "budget_m": b_int,
                                "seed": int(s),
                                "dist_m": float(rec["dist_m"]),
                                "n_obs": int(rec["n_obs"]),
                                "acc": float(rec["acc"]),
                                "macro_f1": float(rec["macro_f1"]),
                                "nll": float(rec["nll"]),
                                "brier": float(rec["brier"]),
                                "ece": float(rec["ece"]),
                                "acc_unobs": float(rec["acc_unobs"]),
                                "macro_f1_unobs": float(rec["macro_f1_unobs"]),
                                "nll_unobs": float(rec["nll_unobs"]),
                                "brier_unobs": float(rec["brier_unobs"]),
                                "ece_unobs": float(rec["ece_unobs"]),
                                "auc_nll": auc_nll
                                if abs(float(b) - b_max) < DIST_MATCH_ATOL
                                else np.nan,
                            }
                        )

    return pd.DataFrame(rows)


def compute_paired_family_stats(
    win_df: pd.DataFrame,
    *,
    model_name: str,
    metric: str,
    comparisons: Sequence[tuple[str, str]],
    budgets_m: Sequence[int],
    blocks: Sequence[str],
    family_name: str,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute paired Wilcoxon (exact) + Holm-Bonferroni + 95% bootstrap CI for one family."""
    sub_m = win_df[win_df["model"] == model_name]
    family_rows: list[dict[str, Any]] = []

    for comp_idx, (strat_a, strat_b) in enumerate(comparisons):
        for b_idx, b in enumerate(budgets_m):
            for r_idx, blk in enumerate(blocks):
                df_a = sub_m[
                    (sub_m["strategy"] == strat_a)
                    & (sub_m["budget_m"] == int(b))
                    & (sub_m["block"] == blk)
                ].set_index("window_id")[metric]
                df_b = sub_m[
                    (sub_m["strategy"] == strat_b)
                    & (sub_m["budget_m"] == int(b))
                    & (sub_m["block"] == blk)
                ].set_index("window_id")[metric]

                common_wins = sorted(set(df_a.index).intersection(set(df_b.index)))
                if not common_wins:
                    continue
                diffs = df_a.loc[common_wins].to_numpy(dtype=np.float64) - df_b.loc[
                    common_wins
                ].to_numpy(dtype=np.float64)
                ci_lo, ci_hi = bootstrap_ci(
                    diffs,
                    n_resamples=n_bootstrap,
                    seed=seed + comp_idx * 100 + b_idx * 10 + r_idx,
                )
                p_raw = paired_wilcoxon_exact(diffs)
                family_rows.append(
                    {
                        "family": family_name,
                        "model": model_name,
                        "metric": metric,
                        "strategy": strat_a,
                        "baseline": strat_b,
                        "budget_m": int(b),
                        "block": blk,
                        "n_windows": len(common_wins),
                        "mean_diff": float(np.mean(diffs)),
                        "median_diff": float(np.median(diffs)),
                        "ci95_lo": ci_lo,
                        "ci95_hi": ci_hi,
                        "n_neg": int(np.sum(diffs < 0.0)),
                        "p_raw": p_raw,
                        "p_holm": float("nan"),
                    }
                )

    if family_rows:
        p_raw_arr = np.array([r["p_raw"] for r in family_rows], dtype=np.float64)
        p_holm_arr = holm_bonferroni(p_raw_arr)
        for r, ph in zip(family_rows, p_holm_arr.tolist(), strict=True):
            r["p_holm"] = ph

    return pd.DataFrame(family_rows)


def evaluate_video_control(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    runs_dir: Path,
    *,
    models: Sequence[str],
) -> pd.DataFrame:
    """Evaluate final B_max map on independent video_obs.csv points pooled across eval windows."""
    proc_dir = Path(config["processed_dir"])
    feature_bands = config.get("feature_bands")
    n_classes = int(config["n_classes"])
    seeds = [int(s) for s in config["seeds"]]
    b_max = int(round(max(float(b) for b in config["budgets_m"])))
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    strategies = ("lawnmower", *ADAPTIVE_STRATEGIES)

    # Preload video points per block
    block_video: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for blk in sorted(eval_wins["block"].unique().tolist()):
        bdir = proc_dir / blk
        vpath = bdir / "video_obs.csv"
        if not vpath.exists():
            continue
        vdf = pd.read_csv(vpath)
        vdf = vdf[vdf["video_class"] >= 0]
        with rasterio.open(bdir / "feat_valid.tif") as ds:
            tf = ds.transform
        vr, vc = rowcol(
            tf,
            vdf["x"].to_numpy(dtype=np.float64),
            vdf["y"].to_numpy(dtype=np.float64),
        )
        block_video[blk] = (
            np.asarray(vr, dtype=np.int64),
            np.asarray(vc, dtype=np.int64),
            vdf["video_class"].to_numpy(dtype=np.int64),
        )

    out_rows: list[dict[str, Any]] = []
    for model_name in models:
        for blk in sorted(eval_wins["block"].unique().tolist()):
            if blk not in block_video:
                continue
            vr_all, vc_all, vy_all = block_video[blk]
            sub_wins = eval_wins[eval_wins["block"] == blk]

            for strat in strategies:
                seed_acc3: list[float] = []
                seed_rock: list[float] = []
                n_pts_total = 0

                for s in seeds:
                    all_preds: list[np.ndarray] = []
                    all_true: list[np.ndarray] = []
                    for wrow in sub_wins.itertuples(index=False):
                        wid = str(wrow.window_id)
                        r0, c0, h, w = int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w)
                        in_w = (
                            (vr_all >= r0) & (vr_all < r0 + h) & (vc_all >= c0) & (vc_all < c0 + w)
                        )
                        if not np.any(in_w):
                            continue

                        run_tag = (
                            f"lawnmower_B{b_max}_seed{s}"
                            if strat == "lawnmower"
                            else f"{strat}_seed{s}"
                        )
                        traj_path = runs_dir / model_name / blk / wid / run_tag / "trajectory.npz"
                        if not traj_path.exists():
                            continue

                        world = World.from_rasters(
                            proc_dir / blk,
                            window=(r0, c0, h, w),
                            feature_bands=feature_bands,
                            n_classes=n_classes,
                        )
                        lr = vr_all[in_w] - r0
                        lc = vc_all[in_w] - c0
                        ly = vy_all[in_w]
                        valid_v = world.valid[lr, lc]
                        if not np.any(valid_v):
                            continue
                        lr, lc, ly = lr[valid_v], lc[valid_v], ly[valid_v]

                        with np.load(traj_path) as data:
                            obs_mask = np.asarray(data["observed_mask"], dtype=bool)
                            obs_labels = np.asarray(data["observed_labels"], dtype=np.int64)

                        obs_r, obs_c = np.nonzero(obs_mask)
                        model = make_model(model_name, config["models"], seed=int(s))
                        model.fit(world.features[obs_r, obs_c], obs_labels[obs_r, obs_c])
                        probs = model.predict_proba(world.features[lr, lc])
                        all_preds.append(np.argmax(probs, axis=1))
                        all_true.append(ly)

                    if all_preds:
                        p_cat = np.concatenate(all_preds)
                        y_cat = np.concatenate(all_true)
                        n_pts_total = int(y_cat.size)
                        seed_acc3.append(float(np.mean(p_cat == y_cat)))
                        seed_rock.append(
                            float(np.mean((p_cat == ROCK_CLASS_ID) == (y_cat == ROCK_CLASS_ID)))
                        )

                if seed_acc3:
                    out_rows.append(
                        {
                            "model": model_name,
                            "block": blk,
                            "strategy": strat,
                            "budget_m": b_max,
                            "n_points": n_pts_total,
                            "acc_3class_mean": float(np.mean(seed_acc3)),
                            "acc_3class_std": float(np.std(seed_acc3, ddof=1))
                            if len(seed_acc3) > 1
                            else 0.0,
                            "acc_rock_mean": float(np.mean(seed_rock)),
                            "acc_rock_std": float(np.std(seed_rock, ddof=1))
                            if len(seed_rock) > 1
                            else 0.0,
                        }
                    )
    return pd.DataFrame(out_rows)


def _waypoint_bbox_frac_up_to(
    waypoints: np.ndarray,
    *,
    max_dist_m: float,
    obs_radius_m: float,
    cell_m: float,
    height: int,
    width: int,
) -> float:
    """Bounding-box area fraction of cells observed along ``waypoints`` up to ``max_dist_m``."""
    if waypoints.ndim != 2 or len(waypoints) == 0:
        return 0.0
    xs: list[float] = [float(waypoints[0, 0])]
    ys: list[float] = [float(waypoints[0, 1])]
    cum = 0.0
    for i in range(1, len(waypoints)):
        x0, y0 = float(waypoints[i - 1, 0]), float(waypoints[i - 1, 1])
        x1, y1 = float(waypoints[i, 0]), float(waypoints[i, 1])
        seg = float(np.hypot(x1 - x0, y1 - y0))
        if cum + seg <= max_dist_m + DIST_MATCH_ATOL:
            xs.append(x1)
            ys.append(y1)
            cum += seg
        else:
            rem = max(0.0, max_dist_m - cum)
            if seg > 1e-12 and rem > 0.0:
                frac = rem / seg
                xs.append(x0 + frac * (x1 - x0))
                ys.append(y0 + frac * (y1 - y0))
            break

    min_x = max(0.0, min(xs) - obs_radius_m)
    max_x = min(width * cell_m, max(xs) + obs_radius_m)
    min_y = max(0.0, min(ys) - obs_radius_m)
    max_y = min(height * cell_m, max(ys) + obs_radius_m)

    c_min = max(0, int(np.floor(min_x / cell_m)))
    c_max = min(width - 1, int(np.floor(max_x / cell_m)))
    r_min = max(0, int(np.floor(min_y / cell_m)))
    r_max = min(height - 1, int(np.floor(max_y / cell_m)))
    bbox_cells = max(0, (r_max - r_min + 1) * (c_max - c_min + 1))
    return float(bbox_cells) / float(height * width)


def compute_bbox_coverage_table(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    runs_dir: Path,
    *,
    models: Sequence[str],
    max_dist_m: float = 4000.0,
) -> pd.DataFrame:
    """Descriptive table of observed-cell bounding-box area fraction up to ``max_dist_m``."""
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    seeds = [int(s) for s in config["seeds"]]
    obs_radius_m = float(config["mission"]["obs_radius_m"])
    cell_m = 5.0
    b_int = int(round(max_dist_m))
    strategies = ("lawnmower", *ADAPTIVE_STRATEGIES)

    rows: list[dict[str, Any]] = []
    for model_name in models:
        for wrow in eval_wins.itertuples(index=False):
            blk = str(wrow.block)
            wid = str(wrow.window_id)
            h, w = int(wrow.h), int(wrow.w)
            w_dir = runs_dir / model_name / blk / wid
            if not w_dir.exists():
                continue
            for strat in strategies:
                seed_vals: list[float] = []
                for s in seeds:
                    tag = (
                        f"lawnmower_B{b_int}_seed{s}"
                        if strat == "lawnmower"
                        else f"{strat}_seed{s}"
                    )
                    tpath = w_dir / tag / "trajectory.npz"
                    if not tpath.exists():
                        continue
                    with np.load(tpath) as data:
                        wps = np.asarray(data["waypoints"], dtype=np.float64)
                    seed_vals.append(
                        _waypoint_bbox_frac_up_to(
                            wps,
                            max_dist_m=max_dist_m,
                            obs_radius_m=obs_radius_m,
                            cell_m=cell_m,
                            height=h,
                            width=w,
                        )
                    )
                if seed_vals:
                    rows.append(
                        {
                            "model": model_name,
                            "block": blk,
                            "window_id": wid,
                            "strategy": strat,
                            "max_dist_m": b_int,
                            "bbox_frac": float(np.mean(seed_vals)),
                        }
                    )
    return pd.DataFrame(rows)
