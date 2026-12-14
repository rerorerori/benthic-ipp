"""Parallel CPU mission runner with atomic persistence and resume support for M6.

Reuses M5's model/window infrastructure read-only without modifying M5/M5b/M5c code.

# docs/specs/06-rollout.md, Sec. 4 & 5; AG-14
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

from benthic.experiments.m5.models import make_model
from benthic.ipp.loop import run_mission
from benthic.ipp.rollout import RolloutHybridStrategy, extract_gp_ard_extras
from benthic.ipp.strategies import Belief, make_strategy
from benthic.ipp.world import World
from benthic.models.base import ProbClassifier

M6_STRATEGIES: tuple[str, ...] = (
    "rollout_hybrid",
    "rollout_hybrid_d1",
    "rollout_hybrid_lab",
)


class M6BeliefHook:
    """``belief_hook`` attaching GP ARD lengthscales/scaler and logging replan time.

    Documents how ``RolloutHybridStrategy`` receives ``ell`` (Spec 06, Sec. 3):
    on every refit, :func:`extract_gp_ard_extras` extracts the geometric mean of all
    SVGP ARD lengthscales in standardized feature space along with ``feat_mean`` and
    ``feat_std`` into ``belief.extras``. It also snapshots ``strategy.mean_replan_time_s``
    at each refit so ``curve.csv`` receives ``t_plan_mean_s`` (AG-14).
    """

    def __init__(self, strategy: RolloutHybridStrategy) -> None:
        self.strategy = strategy
        self.t_plan_mean_s: list[float] = []

    def __call__(
        self,
        model: ProbClassifier,
        world: World,
        belief: Belief,
        refit_index: int,
    ) -> dict[str, np.ndarray]:
        del world, belief, refit_index
        self.t_plan_mean_s.append(self.strategy.mean_replan_time_s)
        return extract_gp_ard_extras(model)


@dataclass(frozen=True)
class M6RunJob:
    """Single self-contained M6 rollout mission job."""

    block: str
    window_id: str
    window: tuple[int, int, int, int]
    strategy: str
    budget_m: float
    seed: int
    run_dir: Path
    config: dict[str, Any]
    overwrite: bool = False


def execute_m6_job(job: M6RunJob) -> dict[str, Any]:
    """Execute one M6 GP rollout mission (CPU-only, thread-capped) with atomic resume."""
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
            "skipped": True,
            "elapsed_s": float(snap.get("elapsed_s", 0.0)),
            "mean_replan_s": float(snap.get("mean_replan_s", float("nan"))),
            "n_replans": int(snap.get("n_replans", 0)),
            "final_nll": float(cdf.iloc[-1]["nll"]),
            "final_acc": float(cdf.iloc[-1]["acc"]),
            "n_refits": int(len(cdf)),
        }

    torch_threads = int(job.config.get("runtime", {}).get("torch_threads", 2))
    torch.set_num_threads(max(1, torch_threads))

    cfg = job.config
    proc_dir = Path(cfg["processed_dir"])
    mission_cfg = cfg["mission"]
    roll_cfg = cfg.get("rollout", {})

    world = World.from_rasters(
        proc_dir / job.block,
        window=job.window,
        feature_bands=cfg.get("feature_bands"),
        n_classes=int(cfg["n_classes"]),
    )

    if job.strategy not in M6_STRATEGIES:
        raise ValueError(f"Unknown M6 strategy {job.strategy!r}.")

    n_lab = (
        int(roll_cfg.get("n_label_samples_lab", 4)) if job.strategy == "rollout_hybrid_lab" else 0
    )
    depth = 1 if job.strategy == "rollout_hybrid_d1" else int(roll_cfg.get("depth", 3))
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
        rollout_n_goal_candidates=int(roll_cfg.get("n_goal_candidates", 12)),
        rollout_depth=depth,
        rollout_gamma=float(roll_cfg.get("gamma", 1.0)),
        rollout_n_label_samples=n_lab,
        rollout_eta_max=float(roll_cfg.get("eta_max", 0.5)),
    )
    assert isinstance(strategy, RolloutHybridStrategy)
    strategy.cheap_update_chunk_size = int(roll_cfg.get("cheap_update_chunk_size", 4096))

    model = make_model("gp", cfg["models"], seed=job.seed)
    hook = M6BeliefHook(strategy)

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
        belief_hook=hook,
        output_dir=None,
    )

    curve = res.curve.copy()
    if len(hook.t_plan_mean_s) != len(curve):
        raise RuntimeError(
            f"t_plan_mean_s length {len(hook.t_plan_mean_s)} != curve rows {len(curve)}"
        )
    curve["t_plan_mean_s"] = hook.t_plan_mean_s

    replan_times = np.asarray(strategy.replan_times_s, dtype=np.float64)
    mean_replan_s = float(np.mean(replan_times)) if replan_times.size > 0 else float("nan")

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
        replan_times_s=replan_times,
    )
    os.replace(tmp_traj, traj_path)

    snap = {
        "model": "gp",
        "strategy": job.strategy,
        "block": job.block,
        "window_id": job.window_id,
        "window": list(job.window),
        "budget_m": float(job.budget_m),
        "seed": job.seed,
        "n_goal_candidates": int(strategy.n_goal_candidates),
        "depth": int(strategy.depth),
        "gamma": float(strategy.gamma),
        "n_label_samples": int(strategy.n_label_samples),
        "eta_max": float(strategy.eta_max),
        "elapsed_s": float(res.elapsed_s),
        "mean_replan_s": mean_replan_s,
        "n_replans": int(replan_times.size),
    }
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(snap, fh, sort_keys=False)

    return {
        "block": job.block,
        "window_id": job.window_id,
        "strategy": job.strategy,
        "budget_m": int(round(job.budget_m)),
        "seed": job.seed,
        "skipped": False,
        "elapsed_s": float(res.elapsed_s),
        "mean_replan_s": mean_replan_s,
        "n_replans": int(replan_times.size),
        "final_nll": float(res.curve.iloc[-1]["nll"]),
        "final_acc": float(res.curve.iloc[-1]["acc"]),
        "n_refits": int(res.n_refits),
    }


def build_m6_jobs(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    window_role: str = "eval",
    strategies: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    subdir_override: str | None = None,
    overwrite: bool = False,
) -> list[M6RunJob]:
    """Build ordered M6 job list following AG-14 layout.

    Layout: ``<output_dir>/runs/gp/<block>/<window_id>/<strategy>/b<B_max>/s<seed>/``.
    """
    base_dir = Path(config["output_dir"]) / (subdir_override or "runs")
    wins = windows_df[windows_df["role"] == window_role].reset_index(drop=True)
    b_max = max(float(b) for b in config["budgets_m"])
    b_max_int = int(round(b_max))
    seed_list = [int(s) for s in (config["seeds"] if seeds is None else seeds)]
    strat_list = (
        list(config.get("rollout", {}).get("strategies", M6_STRATEGIES))
        if strategies is None
        else list(strategies)
    )

    jobs: list[M6RunJob] = []
    for strat in strat_list:
        for wrow in wins.itertuples(index=False):
            blk = str(wrow.block)
            wid = str(wrow.window_id)
            win_tuple = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
            for s in seed_list:
                run_dir = base_dir / "gp" / blk / wid / strat / f"b{b_max_int}" / f"s{s}"
                jobs.append(
                    M6RunJob(
                        block=blk,
                        window_id=wid,
                        window=win_tuple,
                        strategy=strat,
                        budget_m=b_max,
                        seed=s,
                        run_dir=run_dir,
                        config=config,
                        overwrite=overwrite,
                    )
                )
    return jobs


def run_m6_jobs_parallel(
    jobs: list[M6RunJob],
    *,
    n_workers: int = 9,
    log_fn: Any = None,
) -> list[dict[str, Any]]:
    """Run M6 jobs sequentially (``n_workers <= 1``) or in a bounded CPU process pool."""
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
            res = execute_m6_job(job)
            results.append(res)
            n_done += 1
            status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
            _emit(
                f"[{n_done}/{n_total}] {res['window_id']} {res['strategy']} b{res['budget_m']} "
                f"s{res['seed']} {status} nll={res['final_nll']:.4f} "
                f"replan={res['mean_replan_s']:.3f}s ({res['n_replans']})"
            )
        return results

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        fmap = {pool.submit(execute_m6_job, job): job for job in jobs}
        for fut in as_completed(fmap):
            res = fut.result()
            results.append(res)
            n_done += 1
            wall_m = (time.perf_counter() - t0) / 60.0
            status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
            _emit(
                f"[{n_done}/{n_total} | {wall_m:.1f}m] {res['window_id']} {res['strategy']} "
                f"b{res['budget_m']} s{res['seed']} {status} nll={res['final_nll']:.4f} "
                f"replan={res['mean_replan_s']:.3f}s ({res['n_replans']})"
            )
    return results
