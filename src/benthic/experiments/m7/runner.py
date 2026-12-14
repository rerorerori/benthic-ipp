"""Parallel CPU mission runner with atomic persistence and resume support for M7.

Reuses M5's model/window infrastructure read-only without modifying M5/M5b/M5c/M6 code.

# docs/specs/07-feature-cover.md, Sec. 4 & SAPMA-1; AG-15
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from benthic.analysis.spread import _segment_cells_in_mask
from benthic.experiments.m5.models import make_model
from benthic.ipp.fcover import (
    CoverThenAdaptStrategy,
    FCoverHybridStrategy,
    FeatureClusters,
    cluster_coverage_metrics,
    fit_feature_clusters,
)
from benthic.ipp.loop import run_mission
from benthic.ipp.strategies import make_strategy
from benthic.ipp.vehicle import GEOM_EPS
from benthic.ipp.world import World

M7_STRATEGIES: tuple[str, ...] = (
    "fcover_hybrid",
    "fcover_ent_hybrid",
    "cover_then_adapt",
)


def _cluster_coverage_along_curve(
    waypoints: np.ndarray,
    final_observed_mask: np.ndarray,
    curve_dists: np.ndarray,
    clusters: FeatureClusters,
    *,
    cell_m: float,
    obs_radius_m: float,
) -> tuple[list[int], list[float]]:
    """Replay ``waypoints`` to compute ``(n_clusters_obs, pi_cover)`` at each ``curve_dists``."""
    wps = np.asarray(waypoints, dtype=np.float64)
    final_mask = np.asarray(final_observed_mask, dtype=bool)
    dists = np.asarray(curve_dists, dtype=np.float64)

    n_rows = dists.size
    n_obs_list: list[int] = []
    pi_cov_list: list[float] = []
    if n_rows == 0:
        return n_obs_list, pi_cov_list

    cur_mask = np.zeros_like(final_mask, dtype=bool)
    cum_dist = 0.0
    row_idx = 0
    tol = 1e-6

    if wps.ndim == 2 and len(wps) >= 2:
        for i in range(len(wps) - 1):
            if row_idx >= n_rows:
                break
            x0, y0 = float(wps[i, 0]), float(wps[i, 1])
            x1, y1 = float(wps[i + 1, 0]), float(wps[i + 1, 1])
            seg_len = float(np.hypot(x1 - x0, y1 - y0))
            if seg_len <= GEOM_EPS:
                continue

            seg_start = (x0, y0)
            rem_len = seg_len
            dx = (x1 - x0) / seg_len
            dy = (y1 - y0) / seg_len

            while rem_len > GEOM_EPS and row_idx < n_rows:
                target_d = float(dists[row_idx])
                dist_to_t = target_d - cum_dist
                if dist_to_t <= rem_len + tol:
                    step_d = max(0.0, min(rem_len, dist_to_t))
                    seg_end = (seg_start[0] + step_d * dx, seg_start[1] + step_d * dy)
                    r, c = _segment_cells_in_mask(
                        seg_start, seg_end, final_mask, cell_m, obs_radius_m
                    )
                    if r.size > 0:
                        cur_mask[r, c] = True
                    cum_dist += step_d
                    rem_len -= step_d
                    seg_start = seg_end
                    n_cl, pi_c = cluster_coverage_metrics(clusters, cur_mask)
                    n_obs_list.append(n_cl)
                    pi_cov_list.append(pi_c)
                    row_idx += 1
                else:
                    r, c = _segment_cells_in_mask(
                        seg_start, (x1, y1), final_mask, cell_m, obs_radius_m
                    )
                    if r.size > 0:
                        cur_mask[r, c] = True
                    cum_dist += rem_len
                    rem_len = 0.0

    while row_idx < n_rows:
        n_cl, pi_c = cluster_coverage_metrics(clusters, cur_mask)
        n_obs_list.append(n_cl)
        pi_cov_list.append(pi_c)
        row_idx += 1

    return n_obs_list, pi_cov_list


@dataclass(frozen=True)
class M7RunJob:
    """Single self-contained M7 mission job."""

    block: str
    window_id: str
    window: tuple[int, int, int, int]
    strategy: str
    budget_m: float
    seed: int
    k_clusters: int
    run_dir: Path
    config: dict[str, Any]
    overwrite: bool = False


def execute_m7_job(job: M7RunJob) -> dict[str, Any]:
    """Execute one M7 GP mission (CPU-only, thread-capped) with atomic resume."""
    curve_path = job.run_dir / "curve.csv"
    traj_path = job.run_dir / "trajectory.npz"
    cfg_path = job.run_dir / "config.yaml"

    if curve_path.exists() and not job.overwrite:
        cdf = pd.read_csv(curve_path)
        snap = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        return {
            "block": job.block,
            "window_id": job.window_id,
            "strategy": job.strategy,
            "budget_m": int(round(job.budget_m)),
            "seed": job.seed,
            "k_clusters": int(job.k_clusters),
            "skipped": True,
            "elapsed_s": float(snap.get("elapsed_s", 0.0)),
            "final_nll": float(cdf.iloc[-1]["nll"]),
            "final_acc": float(cdf.iloc[-1]["acc"]),
            "final_n_clusters_obs": int(cdf.iloc[-1].get("n_clusters_obs", -1)),
            "final_pi_cover": float(cdf.iloc[-1].get("pi_cover", float("nan"))),
            "n_refits": int(len(cdf)),
        }

    torch_threads = int(job.config.get("runtime", {}).get("torch_threads", 2))
    torch.set_num_threads(max(1, torch_threads))

    cfg = job.config
    proc_dir = Path(cfg["processed_dir"])
    mission_cfg = cfg["mission"]
    fc_cfg = cfg.get("fcover", {})

    world = World.from_rasters(
        proc_dir / job.block,
        window=job.window,
        feature_bands=cfg.get("feature_bands"),
        n_classes=int(cfg["n_classes"]),
    )

    if job.strategy not in M7_STRATEGIES:
        raise ValueError(f"Unknown M7 strategy {job.strategy!r}.")

    # Fit feature clusters once per job (raises ValueError if any cluster is empty -> STOP rule)
    clusters = fit_feature_clusters(
        world.features,
        world.valid,
        K=int(job.k_clusters),
        seed=int(fc_cfg.get("kmeans_seed", 0)),
        n_init=int(fc_cfg.get("kmeans_n_init", 4)),
    )

    strategy = make_strategy(
        job.strategy,
        step_m=float(mission_cfg["step_m"]),
        n_candidates=int(mission_cfg["n_candidates"]),
        obs_radius_m=float(mission_cfg["obs_radius_m"]),
        lane_spacing_m=200.0,
        replan_m=float(mission_cfg["replan_m"]),
        goal_block_m=float(mission_cfg["goal_block_m"]),
        goal_len_m=float(mission_cfg["goal_len_m"]),
        seed=job.seed,
        fcover_k_clusters=int(job.k_clusters),
        fcover_m_scale=float(fc_cfg.get("m_scale", 10.0)),
        fcover_kmeans_seed=int(fc_cfg.get("kmeans_seed", 0)),
        fcover_kmeans_n_init=int(fc_cfg.get("kmeans_n_init", 4)),
        cover_rho=float(fc_cfg.get("cover_rho", 0.5)),
        budget_m=float(job.budget_m),
        lane_spacing_tol_m=float(mission_cfg.get("lane_spacing_tol_m", 1.0)),
    )
    if isinstance(strategy, FCoverHybridStrategy):
        strategy._clusters = clusters

    model = make_model("gp", cfg["models"], seed=job.seed)

    res = run_mission(
        world=world,
        strategy=strategy,
        model=model,
        budget_m=float(job.budget_m),
        init_transect_m=float(mission_cfg["init_transect_m"]),
        obs_radius_m=float(mission_cfg["obs_radius_m"]),
        refit_every_m=float(mission_cfg["refit_every_m"]),
        n_samples=int(mission_cfg["n_samples"]),
        batch_size=int(mission_cfg["batch_size"]),
        seed=job.seed,
        obs_flip_prob=float(mission_cfg["obs_flip_prob"]),
        ece_bins=int(cfg["ece_bins"]),
        exact_refit=True,
        plan_temperature=1.0,
        output_dir=None,
    )

    curve = res.curve.copy()
    n_cl_list, pi_cov_list = _cluster_coverage_along_curve(
        res.waypoints,
        res.observed_mask,
        curve["dist_m"].to_numpy(dtype=np.float64),
        clusters,
        cell_m=world.cell_m,
        obs_radius_m=float(mission_cfg["obs_radius_m"]),
    )
    curve["n_clusters_obs"] = n_cl_list
    curve["pi_cover"] = pi_cov_list

    # Atomic persistence strictly inside job.run_dir
    job.run_dir.mkdir(parents=True, exist_ok=True)
    tmp_curve = job.run_dir / "curve.csv.tmp"
    curve.to_csv(tmp_curve, index=False)
    os.replace(tmp_curve, curve_path)

    tmp_traj = job.run_dir / "trajectory.tmp.npz"
    np.savez_compressed(
        tmp_traj,
        waypoints=res.waypoints,
        observed_mask=res.observed_mask,
        observed_labels=res.observed_labels,
        n_refits=np.int64(res.n_refits),
        elapsed_s=np.float64(res.elapsed_s),
    )
    os.replace(tmp_traj, traj_path)

    snap: dict[str, Any] = {
        "model": "gp",
        "strategy": job.strategy,
        "block": job.block,
        "window_id": job.window_id,
        "window": list(job.window),
        "budget_m": float(job.budget_m),
        "seed": job.seed,
        "k_clusters": int(job.k_clusters),
        "m_scale": float(fc_cfg.get("m_scale", 10.0)),
        "kmeans_seed": int(fc_cfg.get("kmeans_seed", 0)),
        "kmeans_n_init": int(fc_cfg.get("kmeans_n_init", 4)),
        "cover_rho": float(fc_cfg.get("cover_rho", 0.5)),
        "elapsed_s": float(res.elapsed_s),
        "final_n_clusters_obs": int(n_cl_list[-1]),
        "final_pi_cover": float(pi_cov_list[-1]),
    }
    if isinstance(strategy, CoverThenAdaptStrategy):
        snap["lane_spacing_m"] = strategy.lane_spacing_m
        snap["handoff_dist_m"] = strategy.handoff_dist_m
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(snap, fh, sort_keys=False)

    return {
        "block": job.block,
        "window_id": job.window_id,
        "strategy": job.strategy,
        "budget_m": int(round(job.budget_m)),
        "seed": job.seed,
        "k_clusters": int(job.k_clusters),
        "skipped": False,
        "elapsed_s": float(res.elapsed_s),
        "final_nll": float(res.curve.iloc[-1]["nll"]),
        "final_acc": float(res.curve.iloc[-1]["acc"]),
        "final_n_clusters_obs": int(n_cl_list[-1]),
        "final_pi_cover": float(pi_cov_list[-1]),
        "n_refits": int(res.n_refits),
    }


def build_m7_jobs(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    window_role: str = "eval",
    strategies: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    k_clusters_override: int | None = None,
    subdir_override: str | None = None,
    overwrite: bool = False,
) -> list[M7RunJob]:
    """Build ordered M7 job list following AG-15 & SAPMA-1 layout.

    All three strategies run at B = 8000 m (SAPMA-1: ``cover_then_adapt`` B=8000 only):
    ``<output_dir>/runs/gp/<block>/<window_id>/<strategy>/b8000/s<seed>/``.
    """
    base_dir = Path(config["output_dir"]) / (subdir_override or "runs")
    wins = windows_df[windows_df["role"] == window_role].reset_index(drop=True)
    b_max = max(float(b) for b in config["budgets_m"])
    b_max_int = int(round(b_max))
    seed_list = [int(s) for s in (config["seeds"] if seeds is None else seeds)]
    fc_cfg = config.get("fcover", {})
    strat_list = (
        list(fc_cfg.get("strategies", M7_STRATEGIES)) if strategies is None else list(strategies)
    )
    k_val = int(
        fc_cfg.get("k_clusters", 32) if k_clusters_override is None else k_clusters_override
    )

    jobs: list[M7RunJob] = []
    for strat in strat_list:
        for wrow in wins.itertuples(index=False):
            blk = str(wrow.block)
            wid = str(wrow.window_id)
            win_tuple = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
            for s in seed_list:
                run_dir = base_dir / "gp" / blk / wid / strat / f"b{b_max_int}" / f"s{s}"
                jobs.append(
                    M7RunJob(
                        block=blk,
                        window_id=wid,
                        window=win_tuple,
                        strategy=strat,
                        budget_m=b_max,
                        seed=s,
                        k_clusters=k_val,
                        run_dir=run_dir,
                        config=config,
                        overwrite=overwrite,
                    )
                )
    return jobs


def run_m7_jobs_parallel(
    jobs: list[M7RunJob],
    *,
    n_workers: int = 9,
    log_fn: Any = None,
) -> list[dict[str, Any]]:
    """Run M7 jobs sequentially (``n_workers <= 1``) or in a bounded CPU process pool."""
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    n_total = len(jobs)
    n_done = 0

    def _emit(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)
        else:
            print(msg, flush=True)

    if n_workers <= 1:
        for job in jobs:
            res = execute_m7_job(job)
            results.append(res)
            n_done += 1
            status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
            _emit(
                f"[{n_done}/{n_total}] {res['window_id']} {res['strategy']} K={res['k_clusters']} "
                f"b{res['budget_m']} s{res['seed']} {status} nll={res['final_nll']:.4f} "
                f"cl={res['final_n_clusters_obs']}/{res['k_clusters']} "
                f"pi={res['final_pi_cover']:.3f}"
            )
        return results

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        fmap = {pool.submit(execute_m7_job, job): job for job in jobs}
        for fut in as_completed(fmap):
            res = fut.result()
            results.append(res)
            n_done += 1
            wall_m = (time.perf_counter() - t0) / 60.0
            status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
            _emit(
                f"[{n_done}/{n_total} | {wall_m:.1f}m] {res['window_id']} {res['strategy']} "
                f"K={res['k_clusters']} b{res['budget_m']} s{res['seed']} {status} "
                f"nll={res['final_nll']:.4f} "
                f"cl={res['final_n_clusters_obs']}/{res['k_clusters']} "
                f"pi={res['final_pi_cover']:.3f}"
            )
    return results
