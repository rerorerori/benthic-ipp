"""Pre-registered statistical analysis, mechanism metrics, and buffered video check for M5b.

# docs/specs/05b-calibration.md, Sec. 5 & Sec. 8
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
from benthic.experiments.m5.analysis import holm_bonferroni
from benthic.experiments.m5b.conditions import (
    M5B_ADAPTIVE_STRATEGIES,
    M5B_ALL_STRATEGIES,
    NZ_STRATEGIES,
    get_condition,
    make_m5b_model,
)
from benthic.ipp.world import World

DIST_MATCH_ATOL: float = 1e-6
LAWNMOWER_RECON_ATOL: float = 1e-12
ROCK_CLASS_ID: int = 2
VIDEO_BUFFERS_M: tuple[float, ...] = (0.0, 10.0, 20.0)


def paired_wilcoxon_zsplit(diffs: np.ndarray) -> float:
    """Two-sided exact Wilcoxon signed-rank p-value with zero_method='zsplit' (Spec §8)."""
    d = np.asarray(diffs, dtype=np.float64)
    if d.size == 0 or np.all(d == 0.0):
        return float("nan")
    res = wilcoxon(d, alternative="two-sided", zero_method="zsplit", method="exact")
    return float(res.pvalue)


def bootstrap_median_ci(
    values: np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap 95% CI for the median of ``values`` (Spec §8)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = make_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    meds = np.median(arr[idx], axis=1)
    lo = float(np.quantile(meds, 0.5 * alpha))
    hi = float(np.quantile(meds, 1.0 - 0.5 * alpha))
    return (lo, hi)


def _read_t1_m5_curve(
    m5_runs_dir: Path,
    model_name: str,
    block: str,
    window_id: str,
    strategy: str,
    budget_m: int,
    seed: int,
) -> pd.DataFrame | None:
    """Read reused M5 baseline (T=1) curve.csv for GP or Ensemble."""
    w_dir = m5_runs_dir / model_name / block / window_id
    tag = (
        f"lawnmower_B{budget_m}_seed{seed}" if strategy == "lawnmower" else f"{strategy}_seed{seed}"
    )
    cpath = w_dir / tag / "curve.csv"
    if not cpath.is_file():
        return None
    return pd.read_csv(cpath)


def collect_m5b_summaries(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    condition_codes: Sequence[str],
) -> pd.DataFrame:
    """Collect per-(condition, model, block, window_id, strategy, budget_m, seed) rows.

    Reuses M5 GP (T1) and M5 Ensemble (ENS-T1) curves read-only from ``m5_results_dir``.
    """
    m5b_runs = Path(config["output_dir"]) / "runs"
    m5_runs = Path(config["m5_results_dir"]) / "runs"
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    budgets = [int(round(float(b))) for b in config["budgets_m"]]
    b_max = max(budgets)
    seeds = [int(s) for s in config["seeds"]]

    rows: list[dict[str, Any]] = []

    # 1. Reused baselines: T1 (M5 GP) and ENS-T1 (M5 Ensemble)
    for base_code, model_name in (("T1", "gp"), ("ENS-T1", "ensemble")):
        for wrow in eval_wins.itertuples(index=False):
            blk, wid = str(wrow.block), str(wrow.window_id)
            for strat in M5B_ALL_STRATEGIES:
                for b in budgets:
                    for s in seeds:
                        cdf = _read_t1_m5_curve(m5_runs, model_name, blk, wid, strat, b, s)
                        if cdf is None:
                            continue
                        dists = cdf["dist_m"].to_numpy(dtype=np.float64)
                        if strat == "lawnmower":
                            rec = cdf.iloc[-1]
                        else:
                            m_idx = np.where(np.isclose(dists, float(b), atol=DIST_MATCH_ATOL))[0]
                            if m_idx.size == 0:
                                continue
                            rec = cdf.iloc[int(m_idx[0])]
                        rows.append(
                            {
                                "condition": base_code,
                                "model": model_name,
                                "block": blk,
                                "window_id": wid,
                                "strategy": strat,
                                "budget_m": b,
                                "seed": s,
                                "nll_recon": float(rec["nll"]),
                                "ece_recon": float(rec["ece"]),
                                "acc_recon": float(rec["acc"]),
                                "nll_recon_unobs": float(rec["nll_unobs"]),
                                "nll_plan": float(rec["nll"]),
                                "ece_plan": float(rec["ece"]),
                                "nll_cal": float("nan"),
                                "ece_cal": float("nan"),
                                "t_plan": 1.0,
                                "t_oracle": float("nan"),
                                "t_cv": float("nan"),
                                "recal_skipped_total": 0,
                                "rho_ent_err": float("nan"),
                                "edl_vacuity": float("nan"),
                                "edl_bald": float("nan"),
                            }
                        )

    # 2. M5b runs
    for code in condition_codes:
        cond = get_condition(code)
        for wrow in eval_wins.itertuples(index=False):
            blk, wid = str(wrow.block), str(wrow.window_id)
            base = m5b_runs / cond.code / cond.model_name / blk / wid
            if not base.is_dir():
                continue
            for strat in cond.strategies:
                for b in budgets:
                    b_dir = b if strat == "lawnmower" else b_max
                    for s in seeds:
                        cpath = base / strat / f"b{b_dir}" / f"s{s}" / "curve.csv"
                        if not cpath.is_file():
                            continue
                        cdf = pd.read_csv(cpath)
                        dists = cdf["dist_m"].to_numpy(dtype=np.float64)
                        if strat == "lawnmower":
                            rec = cdf.iloc[-1]
                        else:
                            m_idx = np.where(np.isclose(dists, float(b), atol=DIST_MATCH_ATOL))[0]
                            if m_idx.size == 0:
                                continue
                            rec = cdf.iloc[int(m_idx[0])]
                        rows.append(
                            {
                                "condition": cond.code,
                                "model": cond.model_name,
                                "block": blk,
                                "window_id": wid,
                                "strategy": strat,
                                "budget_m": b,
                                "seed": s,
                                "nll_recon": float(rec["nll_recon"]),
                                "ece_recon": float(rec["ece_recon"]),
                                "acc_recon": float(rec["acc_recon"]),
                                "nll_recon_unobs": float(rec["nll_recon_unobs"]),
                                "nll_plan": float(rec["nll_plan"]),
                                "ece_plan": float(rec["ece_plan"]),
                                "nll_cal": float(rec["nll_cal"]),
                                "ece_cal": float(rec["ece_cal"]),
                                "t_plan": float(rec["t_plan"]),
                                "t_oracle": float(rec["t_oracle"]),
                                "t_cv": float(rec["t_cv"]),
                                "recal_skipped_total": int(cdf["recal_skipped"].sum()),
                                "rho_ent_err": float(rec["rho_ent_err"]),
                                "edl_vacuity": float(rec.get("edl_vacuity_obs", float("nan"))),
                                "edl_bald": float(rec.get("edl_bald_obs", float("nan"))),
                            }
                        )

    return pd.DataFrame(rows)


def check_lawnmower_invariance(summary_df: pd.DataFrame) -> dict[str, float]:
    """Verify lawnmower ``nll_recon`` is identical across T1, T05, T2, CV, OR (Spec §8)."""
    lm = summary_df[(summary_df["strategy"] == "lawnmower") & (summary_df["model"] == "gp")]
    base = lm[lm["condition"] == "T1"].set_index(["window_id", "budget_m", "seed"])["nll_recon"]
    max_diffs: dict[str, float] = {}
    for code in ("T05", "T2", "CV", "OR"):
        sub = lm[lm["condition"] == code].set_index(["window_id", "budget_m", "seed"])["nll_recon"]
        common = base.index.intersection(sub.index)
        if len(common) == 0:
            continue
        md = float(np.max(np.abs(sub.loc[common].to_numpy() - base.loc[common].to_numpy())))
        max_diffs[code] = md
        if md > LAWNMOWER_RECON_ATOL:
            raise RuntimeError(
                f"Lawnmower nll_recon invariance violated for {code}: max_abs_diff={md:.3e}"
            )
    return max_diffs


def _compute_paired_family(
    win_df: pd.DataFrame,
    *,
    family_name: str,
    contrasts: Sequence[tuple[str, str, str, str]],
    strategies: Sequence[str],
    budgets: Sequence[int],
    equiv_margin: float = 0.01,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute paired Wilcoxon (zsplit, exact) + Holm + bootstrap median 95% CI + TOST.

    Each contrast is ``(cond_a, col_a, cond_b, col_b)`` where diff = ``val(a) - val(b)``.
    Pooled across both regions (n = 20 windows) per Spec §8, plus regional medians.
    """
    rows: list[dict[str, Any]] = []
    for c_idx, (ca, col_a, cb, col_b) in enumerate(contrasts):
        for s_idx, strat in enumerate(strategies):
            for b_idx, b in enumerate(budgets):
                sub_a = win_df[
                    (win_df["condition"] == ca)
                    & (win_df["strategy"] == strat)
                    & (win_df["budget_m"] == b)
                ].set_index("window_id")
                sub_b = win_df[
                    (win_df["condition"] == cb)
                    & (win_df["strategy"] == strat)
                    & (win_df["budget_m"] == b)
                ].set_index("window_id")

                common = sorted(set(sub_a.index).intersection(set(sub_b.index)))
                if not common:
                    continue
                va = sub_a.loc[common, col_a].to_numpy(dtype=np.float64)
                vb = sub_b.loc[common, col_b].to_numpy(dtype=np.float64)
                diffs = va - vb
                if not np.all(np.isfinite(diffs)):
                    keep = np.isfinite(diffs)
                    diffs = diffs[keep]
                    common = [w for w, k in zip(common, keep.tolist(), strict=True) if k]
                if diffs.size == 0:
                    continue

                ci_lo, ci_hi = bootstrap_median_ci(
                    diffs,
                    n_resamples=n_bootstrap,
                    seed=seed + c_idx * 1000 + s_idx * 100 + b_idx * 10,
                )
                p_raw = paired_wilcoxon_zsplit(diffs)
                equiv = bool((ci_lo > -equiv_margin) and (ci_hi < equiv_margin))

                # Regional descriptive medians
                hmb_mask = np.array(["hmb" in w for w in common], dtype=bool)
                bod_mask = np.array(["bodega" in w for w in common], dtype=bool)
                med_hmb = float(np.median(diffs[hmb_mask])) if np.any(hmb_mask) else float("nan")
                med_bod = float(np.median(diffs[bod_mask])) if np.any(bod_mask) else float("nan")

                rows.append(
                    {
                        "family": family_name,
                        "contrast": f"{ca}({col_a})-{cb}({col_b})",
                        "strategy": strat,
                        "budget_m": int(b),
                        "n_windows": int(diffs.size),
                        "median_diff": float(np.median(diffs)),
                        "mean_diff": float(np.mean(diffs)),
                        "ci95_lo": ci_lo,
                        "ci95_hi": ci_hi,
                        "n_neg": int(np.sum(diffs < 0.0)),
                        "median_hmb": med_hmb,
                        "median_bodega": med_bod,
                        "p_raw": p_raw,
                        "p_holm": float("nan"),
                        "practical_equiv": equiv,
                    }
                )

    if rows:
        p_raw_arr = np.array([r["p_raw"] for r in rows], dtype=np.float64)
        p_holm_arr = holm_bonferroni(p_raw_arr)
        for r, ph in zip(rows, p_holm_arr.tolist(), strict=True):
            r["p_holm"] = ph
    return pd.DataFrame(rows)


def compute_all_m5b_stats(
    summary_df: pd.DataFrame,
    *,
    budgets: Sequence[int],
    equiv_margin: float = 0.01,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Family A (18), Family B (18), and Secondary Holm families (Spec §8)."""
    val_cols = [
        "nll_recon",
        "ece_recon",
        "acc_recon",
        "nll_recon_unobs",
        "nll_plan",
        "ece_plan",
        "nll_cal",
        "ece_cal",
        "rho_ent_err",
    ]
    win_df = summary_df.groupby(
        ["condition", "model", "block", "window_id", "strategy", "budget_m"],
        as_index=False,
    )[val_cols].mean()

    fam_a = _compute_paired_family(
        win_df,
        family_name="familyA_S1_temp_nll_recon",
        contrasts=[
            ("T05", "nll_recon", "T1", "nll_recon"),
            ("T2", "nll_recon", "T1", "nll_recon"),
        ],
        strategies=M5B_ADAPTIVE_STRATEGIES,
        budgets=budgets,
        equiv_margin=equiv_margin,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    fam_b = _compute_paired_family(
        win_df,
        family_name="familyB_S2_cv",
        contrasts=[
            ("CV", "nll_cal", "T1", "nll_recon"),
            ("CV", "nll_recon", "T1", "nll_recon"),
        ],
        strategies=M5B_ADAPTIVE_STRATEGIES,
        budgets=budgets,
        equiv_margin=equiv_margin,
        n_bootstrap=n_bootstrap,
        seed=seed + 10_000,
    )

    sec_frames: list[pd.DataFrame] = []
    present = set(win_df["condition"].unique().tolist())

    if "OR" in present:
        sec_frames.append(
            _compute_paired_family(
                win_df,
                family_name="secondary_OR_vs_T1",
                contrasts=[
                    ("OR", "nll_plan", "T1", "nll_recon"),
                    ("OR", "nll_recon", "T1", "nll_recon"),
                ],
                strategies=M5B_ADAPTIVE_STRATEGIES,
                budgets=budgets,
                equiv_margin=equiv_margin,
                n_bootstrap=n_bootstrap,
                seed=seed + 20_000,
            )
        )

    for offset, nz_code in ((30_000, "NZ10"), (35_000, "NZ20")):
        if nz_code in present:
            sec_frames.append(
                _compute_paired_family(
                    win_df,
                    family_name=f"secondary_{nz_code}_vs_T1",
                    contrasts=[(nz_code, "nll_recon", "T1", "nll_recon")],
                    strategies=NZ_STRATEGIES,
                    budgets=budgets,
                    equiv_margin=equiv_margin,
                    n_bootstrap=n_bootstrap,
                    seed=seed + offset,
                )
            )

    if "EDL" in present:
        sec_frames.append(
            _compute_paired_family(
                win_df,
                family_name="secondary_EDL_vs_GP",
                contrasts=[("EDL", "nll_recon", "T1", "nll_recon")],
                strategies=M5B_ALL_STRATEGIES,
                budgets=budgets,
                equiv_margin=equiv_margin,
                n_bootstrap=n_bootstrap,
                seed=seed + 40_000,
            )
        )

    ens_contrasts: list[tuple[str, str, str, str]] = []
    if "ENS-T05" in present and "ENS-T1" in present:
        ens_contrasts.append(("ENS-T05", "nll_recon", "ENS-T1", "nll_recon"))
    if "ENS-T2" in present and "ENS-T1" in present:
        ens_contrasts.append(("ENS-T2", "nll_recon", "ENS-T1", "nll_recon"))
    if ens_contrasts:
        sec_frames.append(
            _compute_paired_family(
                win_df,
                family_name="secondary_ENS_temp",
                contrasts=ens_contrasts,
                strategies=M5B_ADAPTIVE_STRATEGIES,
                budgets=budgets,
                equiv_margin=equiv_margin,
                n_bootstrap=n_bootstrap,
                seed=seed + 50_000,
            )
        )

    sec_df = pd.concat(sec_frames, ignore_index=True) if sec_frames else pd.DataFrame()
    return fam_a, fam_b, sec_df


def _observed_mask_up_to(
    waypoints: np.ndarray,
    *,
    max_dist_m: float,
    obs_radius_m: float,
    cell_m: float,
    height: int,
    width: int,
) -> np.ndarray:
    """Reconstruct boolean observed-cell set along ``waypoints`` truncated at ``max_dist_m``."""
    mask = np.zeros((height, width), dtype=bool)
    if waypoints.ndim != 2 or len(waypoints) == 0:
        return mask
    r_px = obs_radius_m / cell_m
    cum = 0.0
    pts: list[tuple[float, float]] = [(float(waypoints[0, 0]), float(waypoints[0, 1]))]
    for i in range(1, len(waypoints)):
        x0, y0 = float(waypoints[i - 1, 0]), float(waypoints[i - 1, 1])
        x1, y1 = float(waypoints[i, 0]), float(waypoints[i, 1])
        seg = float(np.hypot(x1 - x0, y1 - y0))
        if cum + seg <= max_dist_m + DIST_MATCH_ATOL:
            pts.append((x1, y1))
            cum += seg
        else:
            rem = max(0.0, max_dist_m - cum)
            if seg > 1e-12 and rem > 0.0:
                frac = rem / seg
                pts.append((x0 + frac * (x1 - x0), y0 + frac * (y1 - y0)))
            break

    # Rasterize segments via dense sampling along each segment (step = 0.5 * cell_m)
    step = 0.5 * cell_m
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:], strict=True):
        seg = float(np.hypot(x1 - x0, y1 - y0))
        n_steps = max(1, int(np.ceil(seg / step)))
        ts = np.linspace(0.0, 1.0, n_steps + 1)
        xs = x0 + ts * (x1 - x0)
        ys = y0 + ts * (y1 - y0)
        cs = np.clip(np.floor(xs / cell_m).astype(np.int64), 0, width - 1)
        rs = np.clip(np.floor(ys / cell_m).astype(np.int64), 0, height - 1)
        if r_px <= 0.5 + 1e-9:
            mask[rs, cs] = True
        else:
            rad = int(np.ceil(r_px))
            for r, c in zip(rs.tolist(), cs.tolist(), strict=True):
                r_lo, r_hi = max(0, r - rad), min(height, r + rad + 1)
                c_lo, c_hi = max(0, c - rad), min(width, c + rad + 1)
                mask[r_lo:r_hi, c_lo:c_hi] = True
    return mask


def compute_mechanism_table(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    condition_codes: Sequence[str] = ("T05", "T2", "CV", "OR"),
) -> pd.DataFrame:
    """Compute Jaccard vs T1 (4000 & 8000 m), rho_ent_err, and |log T_cv - log T_or|."""
    m5b_runs = Path(config["output_dir"]) / "runs"
    m5_runs = Path(config["m5_results_dir"]) / "runs" / "gp"
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    seeds = [int(s) for s in config["seeds"]]
    b_max = int(round(max(float(b) for b in config["budgets_m"])))
    obs_radius_m = float(config["mission"]["obs_radius_m"])

    rows: list[dict[str, Any]] = []
    for code in condition_codes:
        cond = get_condition(code)
        if cond.model_name != "gp":
            continue
        for wrow in eval_wins.itertuples(index=False):
            blk, wid = str(wrow.block), str(wrow.window_id)
            h, w = int(wrow.h), int(wrow.w)
            for strat in M5B_ADAPTIVE_STRATEGIES:
                for s in seeds:
                    t1_traj = m5_runs / blk / wid / f"{strat}_seed{s}" / "trajectory.npz"
                    c_dir = m5b_runs / cond.code / "gp" / blk / wid / strat / f"b{b_max}" / f"s{s}"
                    c_traj = c_dir / "trajectory.npz"
                    c_curve = c_dir / "curve.csv"
                    if not t1_traj.is_file() or not c_traj.is_file() or not c_curve.is_file():
                        continue
                    with np.load(t1_traj) as d1, np.load(c_traj) as d2:
                        wp1 = np.asarray(d1["waypoints"], dtype=np.float64)
                        wp2 = np.asarray(d2["waypoints"], dtype=np.float64)
                        m1_full = np.asarray(d1["observed_mask"], dtype=bool)
                        m2_full = np.asarray(d2["observed_mask"], dtype=bool)
                    m1_4k = _observed_mask_up_to(
                        wp1,
                        max_dist_m=4000.0,
                        obs_radius_m=obs_radius_m,
                        cell_m=5.0,
                        height=h,
                        width=w,
                    )
                    m2_4k = _observed_mask_up_to(
                        wp2,
                        max_dist_m=4000.0,
                        obs_radius_m=obs_radius_m,
                        cell_m=5.0,
                        height=h,
                        width=w,
                    )
                    u4 = int(np.sum(m1_4k | m2_4k))
                    j4 = float(np.sum(m1_4k & m2_4k)) / u4 if u4 > 0 else float("nan")
                    u8 = int(np.sum(m1_full | m2_full))
                    j8 = float(np.sum(m1_full & m2_full)) / u8 if u8 > 0 else float("nan")

                    cdf = pd.read_csv(c_curve)
                    rho_mean = float(cdf["rho_ent_err"].dropna().mean())
                    if cond.code == "CV":
                        t_cv = cdf["t_cv"].to_numpy(dtype=np.float64)
                        t_or = cdf["t_oracle"].to_numpy(dtype=np.float64)
                        ok = np.isfinite(t_cv) & np.isfinite(t_or) & (t_cv > 0) & (t_or > 0)
                        t_bias = (
                            float(np.mean(np.abs(np.log(t_cv[ok]) - np.log(t_or[ok]))))
                            if np.any(ok)
                            else float("nan")
                        )
                    else:
                        t_bias = float("nan")

                    rows.append(
                        {
                            "condition": cond.code,
                            "block": blk,
                            "window_id": wid,
                            "strategy": strat,
                            "seed": s,
                            "jaccard_4000": j4,
                            "jaccard_8000": j8,
                            "rho_ent_err_mean": rho_mean,
                            "abs_log_t_cv_or_bias": t_bias,
                        }
                    )
    return pd.DataFrame(rows)


def evaluate_m5b_video_buffered(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    condition_codes: Sequence[str],
    buffers_m: Sequence[float] = VIDEO_BUFFERS_M,
) -> pd.DataFrame:
    """Evaluate B=8000 maps on video_obs.csv with 0, 10, 20 m majority-vote buffers (Spec §5)."""
    proc_dir = Path(config["processed_dir"])
    m5b_runs = Path(config["output_dir"]) / "runs"
    feature_bands = config["feature_bands"]
    n_classes = int(config["n_classes"])
    seeds = [int(s) for s in config["seeds"]]
    b_max = int(round(max(float(b) for b in config["budgets_m"])))
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)

    # Preload video points per block
    block_video: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for blk in sorted(eval_wins["block"].unique().tolist()):
        bdir = proc_dir / blk
        vpath = bdir / "video_obs.csv"
        if not vpath.is_file():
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
    for code in condition_codes:
        cond = get_condition(code)
        for blk in sorted(eval_wins["block"].unique().tolist()):
            if blk not in block_video:
                continue
            vr_all, vc_all, vy_all = block_video[blk]
            sub_wins = eval_wins[eval_wins["block"] == blk]

            for strat in cond.strategies:
                buf_accs: dict[float, list[float]] = {float(bm): [] for bm in buffers_m}
                n_pts_total = 0

                for s in seeds:
                    preds_by_buf: dict[float, list[np.ndarray]] = {
                        float(bm): [] for bm in buffers_m
                    }
                    true_list: list[np.ndarray] = []

                    for wrow in sub_wins.itertuples(index=False):
                        wid = str(wrow.window_id)
                        r0, c0, h, w = int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w)
                        in_w = (
                            (vr_all >= r0) & (vr_all < r0 + h) & (vc_all >= c0) & (vc_all < c0 + w)
                        )
                        if not np.any(in_w):
                            continue
                        tpath = (
                            m5b_runs
                            / cond.code
                            / cond.model_name
                            / blk
                            / wid
                            / strat
                            / f"b{b_max}"
                            / f"s{s}"
                            / "trajectory.npz"
                        )
                        if not tpath.is_file():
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

                        with np.load(tpath) as data:
                            obs_mask = np.asarray(data["observed_mask"], dtype=bool)
                            obs_labels = np.asarray(data["observed_labels"], dtype=np.int64)
                        obs_r, obs_c = np.nonzero(obs_mask)
                        model = make_m5b_model(cond.model_name, config["models"], seed=s)
                        model.fit(world.features[obs_r, obs_c], obs_labels[obs_r, obs_c])

                        # Predict class map on valid cells of window once
                        vr_w, vc_w = np.nonzero(world.valid)
                        probs_w = model.predict_proba(world.features[vr_w, vc_w])
                        pred_grid = np.full((h, w), -1, dtype=np.int64)
                        pred_grid[vr_w, vc_w] = np.argmax(probs_w, axis=1)

                        true_list.append(ly)
                        for bm in buffers_m:
                            rad_px = int(round(float(bm) / world.cell_m))
                            b_preds = np.empty(len(lr), dtype=np.int64)
                            for idx, (r, c) in enumerate(
                                zip(lr.tolist(), lc.tolist(), strict=True)
                            ):
                                if rad_px == 0:
                                    b_preds[idx] = pred_grid[r, c]
                                else:
                                    r_lo, r_hi = max(0, r - rad_px), min(h, r + rad_px + 1)
                                    c_lo, c_hi = max(0, c - rad_px), min(w, c + rad_px + 1)
                                    rr, cc = np.ogrid[r_lo:r_hi, c_lo:c_hi]
                                    disk = ((rr - r) ** 2 + (cc - c) ** 2) <= rad_px * rad_px
                                    vals = pred_grid[r_lo:r_hi, c_lo:c_hi][disk]
                                    vals = vals[vals >= 0]
                                    b_preds[idx] = int(
                                        np.bincount(vals, minlength=n_classes).argmax()
                                    )
                            preds_by_buf[float(bm)].append(b_preds)

                    if true_list:
                        y_cat = np.concatenate(true_list)
                        n_pts_total = int(y_cat.size)
                        for bm in buffers_m:
                            p_cat = np.concatenate(preds_by_buf[float(bm)])
                            buf_accs[float(bm)].append(float(np.mean(p_cat == y_cat)))

                if n_pts_total > 0 and buf_accs[float(buffers_m[0])]:
                    for bm in buffers_m:
                        vals_b = buf_accs[float(bm)]
                        out_rows.append(
                            {
                                "condition": cond.code,
                                "model": cond.model_name,
                                "block": blk,
                                "strategy": strat,
                                "buffer_m": float(bm),
                                "n_points": n_pts_total,
                                "acc_mean": float(np.mean(vals_b)),
                                "acc_std": float(np.std(vals_b, ddof=1))
                                if len(vals_b) > 1
                                else 0.0,
                            }
                        )
    return pd.DataFrame(out_rows)
