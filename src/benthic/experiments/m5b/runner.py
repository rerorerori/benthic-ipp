"""Parallel CPU mission runner with atomic persistence and resume support for M5b.

Reuses M5's world/strategy/model infrastructure read-only without modifying
``src/benthic/experiments/m5/*``.

# docs/specs/05b-calibration.md, Sec. 4, 5, 11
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

from benthic.experiments.m5b.conditions import (
    PRIORITY_ORDER,
    get_condition,
    make_m5b_model,
)
from benthic.ipp.loop import (
    DEFAULT_RECAL_EVERY_M,
    DEFAULT_RECAL_MIN_FOLD_OBS,
    DEFAULT_RECAL_N_FOLDS,
    DEFAULT_RECAL_SEG_M,
    DEFAULT_RHO_MAX_CELLS,
    run_mission,
    sample_initial_transect,
)
from benthic.ipp.strategies import budget_matched_lane_spacing, make_strategy
from benthic.ipp.world import World
from benthic.models.calibration import DEFAULT_T_GRID


@dataclass(frozen=True)
class M5bRunJob:
    """Single self-contained M5b IPP mission job."""

    condition_code: str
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


def _resolve_t_grid(config: dict[str, Any]) -> np.ndarray:
    tcfg = config.get("t_grid")
    if not tcfg:
        return DEFAULT_T_GRID
    return np.power(
        2.0,
        np.linspace(float(tcfg["log2_min"]), float(tcfg["log2_max"]), int(tcfg["num"])),
    )


def execute_m5b_job(job: M5bRunJob) -> dict[str, Any]:
    """Execute one M5b IPP mission (CPU-only, thread-capped) with atomic save & resume."""
    curve_path = job.run_dir / "curve.csv"
    traj_path = job.run_dir / "trajectory.npz"
    if curve_path.exists() and not job.overwrite:
        cdf = pd.read_csv(curve_path)
        return {
            "condition": job.condition_code,
            "model": job.model_name,
            "block": job.block,
            "window_id": job.window_id,
            "strategy": job.strategy_name,
            "budget_m": int(round(job.budget_m)),
            "seed": job.seed,
            "skipped": True,
            "elapsed_s": 0.0,
            "final_nll_recon": float(cdf.iloc[-1]["nll_recon"]),
            "final_nll_plan": float(cdf.iloc[-1]["nll_plan"]),
            "n_refits": int(len(cdf)),
            "recal_skipped_total": int(cdf["recal_skipped"].sum()),
        }

    torch_threads = int(job.config.get("runtime", {}).get("torch_threads", 2))
    torch.set_num_threads(max(1, torch_threads))

    cond = get_condition(job.condition_code)
    cfg = job.config
    proc_dir = Path(cfg["processed_dir"])
    mission_cfg = cfg["mission"]
    recal_cfg = cfg.get("recal", {})
    t_grid = _resolve_t_grid(cfg)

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
        lane_spacing_m = 200.0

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

    def _factory() -> Any:
        return make_m5b_model(job.model_name, cfg["models"], seed=job.seed)

    model = _factory()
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
        obs_flip_prob=float(cond.obs_flip_prob),
        ece_bins=int(cfg["ece_bins"]),
        exact_refit=True,
        plan_temperature=cond.plan_temperature,
        recal_every_m=float(recal_cfg.get("every_m", DEFAULT_RECAL_EVERY_M)),
        recal_seg_m=float(recal_cfg.get("seg_m", DEFAULT_RECAL_SEG_M)),
        recal_n_folds=int(recal_cfg.get("n_folds", DEFAULT_RECAL_N_FOLDS)),
        recal_min_fold_obs=int(recal_cfg.get("min_fold_obs", DEFAULT_RECAL_MIN_FOLD_OBS)),
        t_grid=t_grid,
        model_factory=_factory,
        rho_max_cells=int(cfg.get("rho_max_cells", DEFAULT_RHO_MAX_CELLS)),
        output_dir=None,
    )

    # Atomic write to job.run_dir (always inside M5b output_dir, never main repo)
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
        "condition": job.condition_code,
        "model": job.model_name,
        "plan_temperature": cond.plan_temperature,
        "obs_flip_prob": float(cond.obs_flip_prob),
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
        "condition": job.condition_code,
        "model": job.model_name,
        "block": job.block,
        "window_id": job.window_id,
        "strategy": job.strategy_name,
        "budget_m": int(round(job.budget_m)),
        "seed": job.seed,
        "skipped": False,
        "elapsed_s": float(res.elapsed_s),
        "final_nll_recon": float(res.curve.iloc[-1]["nll_recon"]),
        "final_nll_plan": float(res.curve.iloc[-1]["nll_plan"]),
        "n_refits": int(res.n_refits),
        "recal_skipped_total": int(res.curve["recal_skipped"].sum()),
    }


def build_m5b_jobs(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    condition_codes: Sequence[str] = PRIORITY_ORDER,
    window_role: str = "eval",
    overwrite: bool = False,
) -> list[M5bRunJob]:
    """Build ordered M5b job list following Spec §11 directory layout.

    Layout: ``<output_dir>/runs/<cond>/<model>/<block>/<window_id>/<strategy>/b<budget>/s<seed>/``.
    """
    runs_dir = Path(config["output_dir"]) / "runs"
    wins = windows_df[windows_df["role"] == window_role].reset_index(drop=True)
    budgets = [float(b) for b in config["budgets_m"]]
    b_max = max(budgets)
    b_max_int = int(round(b_max))
    seeds = [int(s) for s in config["seeds"]]

    jobs: list[M5bRunJob] = []
    for code in condition_codes:
        cond = get_condition(code)
        for wrow in wins.itertuples(index=False):
            blk = str(wrow.block)
            wid = str(wrow.window_id)
            win_tuple = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
            base = runs_dir / cond.code / cond.model_name / blk / wid

            for strat in cond.strategies:
                if strat == "lawnmower":
                    for b in budgets:
                        b_int = int(round(b))
                        for s in seeds:
                            jobs.append(
                                M5bRunJob(
                                    condition_code=cond.code,
                                    model_name=cond.model_name,
                                    block=blk,
                                    window_id=wid,
                                    window=win_tuple,
                                    strategy_name=strat,
                                    budget_m=b,
                                    seed=s,
                                    run_dir=base / strat / f"b{b_int}" / f"s{s}",
                                    config=config,
                                    overwrite=overwrite,
                                )
                            )
                else:
                    for s in seeds:
                        jobs.append(
                            M5bRunJob(
                                condition_code=cond.code,
                                model_name=cond.model_name,
                                block=blk,
                                window_id=wid,
                                window=win_tuple,
                                strategy_name=strat,
                                budget_m=b_max,
                                seed=s,
                                run_dir=base / strat / f"b{b_max_int}" / f"s{s}",
                                config=config,
                                overwrite=overwrite,
                            )
                        )
    return jobs


def run_m5b_jobs_parallel(
    jobs: list[M5bRunJob],
    *,
    n_workers: int = 4,
) -> list[dict[str, Any]]:
    """Run M5b jobs sequentially (``n_workers <= 1``) or in a bounded CPU process pool."""
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    n_total = len(jobs)
    n_done = 0

    if n_workers <= 1:
        for job in jobs:
            res = execute_m5b_job(job)
            results.append(res)
            n_done += 1
            if not res["skipped"] or n_done % 50 == 0 or n_done == n_total:
                status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
                print(
                    f"[{n_done}/{n_total}] {res['condition']}/{res['model']} {res['window_id']} "
                    f"{res['strategy']} b{res['budget_m']} s{res['seed']} {status} "
                    f"nll_recon={res['final_nll_recon']:.4f}",
                    flush=True,
                )
        return results

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        fmap = {pool.submit(execute_m5b_job, job): job for job in jobs}
        for fut in as_completed(fmap):
            res = fut.result()
            results.append(res)
            n_done += 1
            if not res["skipped"] or n_done % 50 == 0 or n_done == n_total:
                wall_m = (time.perf_counter() - t0) / 60.0
                status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
                print(
                    f"[{n_done}/{n_total} | {wall_m:.1f}m] {res['condition']}/{res['model']} "
                    f"{res['window_id']} {res['strategy']} b{res['budget_m']} s{res['seed']} "
                    f"{status} nll_recon={res['final_nll_recon']:.4f}",
                    flush=True,
                )
    return results
