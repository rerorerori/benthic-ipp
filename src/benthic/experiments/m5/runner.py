"""Parallel CPU mission runner with atomic persistence and resume support for M5.

# docs/specs/05-experiments.md §4, §6, §10
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from benthic.experiments.m5.analysis import ADAPTIVE_STRATEGIES
from benthic.experiments.m5.models import make_model
from benthic.ipp.loop import run_mission, sample_initial_transect
from benthic.ipp.strategies import budget_matched_lane_spacing, make_strategy
from benthic.ipp.world import World


@dataclass(frozen=True)
class RunJob:
    """Single self-contained M5 IPP mission job."""

    model_name: str
    block: str
    window_id: str
    window: tuple[int, int, int, int]
    strategy_name: str
    budget_m: float
    seed: int
    run_dir: Path
    config: dict[str, Any]
    overwrite: bool = False


def execute_single_job(job: RunJob) -> dict[str, Any]:
    """Execute one M5 IPP mission (CPU-only, thread-capped) with atomic save & resume."""
    curve_path = job.run_dir / "curve.csv"
    traj_path = job.run_dir / "trajectory.npz"
    if curve_path.exists() and not job.overwrite:
        cdf = pd.read_csv(curve_path)
        return {
            "model": job.model_name,
            "block": job.block,
            "window_id": job.window_id,
            "strategy": job.strategy_name,
            "budget_m": int(round(job.budget_m)),
            "seed": job.seed,
            "skipped": True,
            "elapsed_s": 0.0,
            "final_nll": float(cdf.iloc[-1]["nll"]),
            "final_acc": float(cdf.iloc[-1]["acc"]),
            "n_refits": int(len(cdf)),
        }

    torch_threads = int(job.config.get("runtime", {}).get("torch_threads", 2))
    torch.set_num_threads(max(1, torch_threads))

    cfg = job.config
    proc_dir = Path(cfg["processed_dir"])
    mission_cfg = cfg["mission"]
    world = World.from_rasters(
        proc_dir / job.block,
        window=job.window,
        feature_bands=cfg.get("feature_bands"),
        n_classes=int(cfg["n_classes"]),
    )

    init_m = float(mission_cfg["init_transect_m"])
    obs_radius_m = float(mission_cfg["obs_radius_m"])
    lane_tol_m = float(mission_cfg.get("lane_spacing_tol_m", 1.0))

    if job.strategy_name == "lawnmower":
        _start_xy, init_end = sample_initial_transect(
            world=world, init_transect_m=init_m, seed=job.seed
        )
        remaining_m = float(job.budget_m) - init_m
        lane_spacing_m = budget_matched_lane_spacing(
            world=world,
            start_xy=init_end,
            remaining_m=remaining_m,
            obs_radius_m=obs_radius_m,
            tol_m=lane_tol_m,
        )
    else:
        lane_spacing_m = 200.0  # unused by adaptive strategies

    strategy = make_strategy(
        job.strategy_name,
        step_m=float(mission_cfg["step_m"]),
        n_candidates=int(mission_cfg["n_candidates"]),
        obs_radius_m=obs_radius_m,
        lane_spacing_m=lane_spacing_m,
        replan_m=float(mission_cfg["replan_m"]),
        goal_block_m=float(mission_cfg["goal_block_m"]),
        goal_len_m=float(mission_cfg["goal_len_m"]),
        seed=job.seed,
    )
    model = make_model(job.model_name, cfg["models"], seed=job.seed)

    res = run_mission(
        world=world,
        strategy=strategy,
        model=model,
        budget_m=float(job.budget_m),
        init_transect_m=init_m,
        obs_radius_m=obs_radius_m,
        refit_every_m=float(mission_cfg["refit_every_m"]),
        n_samples=int(mission_cfg["n_samples"]),
        batch_size=int(mission_cfg["batch_size"]),
        seed=job.seed,
        obs_flip_prob=float(mission_cfg["obs_flip_prob"]),
        ece_bins=int(cfg["ece_bins"]),
        exact_refit=True,
        output_dir=None,
    )

    # Atomic write to run_dir
    job.run_dir.mkdir(parents=True, exist_ok=True)
    tmp_curve = job.run_dir / "curve.csv.tmp"
    res.curve.to_csv(tmp_curve, index=False)
    os.replace(tmp_curve, curve_path)

    tmp_traj = job.run_dir / "trajectory.tmp.npz"
    np.savez_compressed(
        tmp_traj,
        waypoints=res.waypoints,
        observed_mask=res.observed_mask,
        observed_labels=res.observed_labels,
        n_refits=np.int64(res.n_refits),
        elapsed_s=np.float64(res.elapsed_s),
        lane_spacing_m=np.float64(lane_spacing_m),
    )
    os.replace(tmp_traj, traj_path)

    snap = {
        "model": job.model_name,
        "block": job.block,
        "window_id": job.window_id,
        "window": list(job.window),
        "strategy": job.strategy_name,
        "budget_m": float(job.budget_m),
        "seed": job.seed,
        "lane_spacing_m": float(lane_spacing_m),
        "elapsed_s": float(res.elapsed_s),
    }
    with (job.run_dir / "config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(snap, fh, sort_keys=False)

    return {
        "model": job.model_name,
        "block": job.block,
        "window_id": job.window_id,
        "strategy": job.strategy_name,
        "budget_m": int(round(job.budget_m)),
        "seed": job.seed,
        "skipped": False,
        "elapsed_s": float(res.elapsed_s),
        "final_nll": float(res.curve.iloc[-1]["nll"]),
        "final_acc": float(res.curve.iloc[-1]["acc"]),
        "n_refits": int(res.n_refits),
    }


def build_eval_jobs(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    models: list[str],
    overwrite: bool = False,
) -> list[RunJob]:
    """Build ordered list of all M5 evaluation jobs (GP first, then Ensemble)."""
    runs_dir = Path(config["output_dir"]) / "runs"
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    budgets = [float(b) for b in config["budgets_m"]]
    b_max = max(budgets)
    seeds = [int(s) for s in config["seeds"]]

    ens_budgets = [
        float(b) for b in config.get("ensemble_budgets_m", budgets)
    ]

    jobs: list[RunJob] = []
    for model_name in models:
        m_budgets = budgets if model_name == "gp" else ens_budgets
        m_bmax = max(m_budgets)
        for wrow in eval_wins.itertuples(index=False):
            blk = str(wrow.block)
            wid = str(wrow.window_id)
            win_tuple = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
            w_dir = runs_dir / model_name / blk / wid

            # Lawnmower: separate budget-matched run per budget
            for b in m_budgets:
                b_int = int(round(b))
                for s in seeds:
                    jobs.append(
                        RunJob(
                            model_name=model_name,
                            block=blk,
                            window_id=wid,
                            window=win_tuple,
                            strategy_name="lawnmower",
                            budget_m=b,
                            seed=s,
                            run_dir=w_dir / f"lawnmower_B{b_int}_seed{s}",
                            config=config,
                            overwrite=overwrite,
                        )
                    )

            # Adaptive strategies: single run at B_max (or m_bmax)
            for strat in ADAPTIVE_STRATEGIES:
                for s in seeds:
                    jobs.append(
                        RunJob(
                            model_name=model_name,
                            block=blk,
                            window_id=wid,
                            window=win_tuple,
                            strategy_name=strat,
                            budget_m=b_max if model_name == "gp" else m_bmax,
                            seed=s,
                            run_dir=w_dir / f"{strat}_seed{s}",
                            config=config,
                            overwrite=overwrite,
                        )
                    )
    return jobs


def run_jobs_parallel(
    jobs: list[RunJob],
    *,
    n_workers: int = 4,
) -> list[dict[str, Any]]:
    """Run jobs using a ProcessPoolExecutor (or sequentially if n_workers <= 1)."""
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    n_total = len(jobs)
    n_done = 0

    if n_workers <= 1:
        for job in jobs:
            res = execute_single_job(job)
            results.append(res)
            n_done += 1
            if not res["skipped"] or n_done % 50 == 0 or n_done == n_total:
                status_str = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
                print(
                    f"[{n_done}/{n_total}] {res['model']} {res['window_id']} "
                    f"{res['strategy']} B={res['budget_m']} s={res['seed']} "
                    f"{status_str} nll={res['final_nll']:.4f}",
                    flush=True,
                )
        return results

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        future_map = {pool.submit(execute_single_job, job): job for job in jobs}
        for fut in as_completed(future_map):
            res = fut.result()
            results.append(res)
            n_done += 1
            if not res["skipped"] or n_done % 50 == 0 or n_done == n_total:
                wall_m = (time.perf_counter() - t0) / 60.0
                status_str = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
                print(
                    f"[{n_done}/{n_total} | {wall_m:.1f}m] {res['model']} {res['window_id']} "
                    f"{res['strategy']} B={res['budget_m']} s={res['seed']} "
                    f"{status_str} nll={res['final_nll']:.4f}",
                    flush=True,
                )
    return results
