"""Parallel CPU mission runner with atomic persistence and resume support for M5c.

Reuses M5's model/window infrastructure read-only without modifying
``src/benthic/experiments/m5/*`` or ``src/benthic/experiments/m5b/*``.

# docs/specs/05c-ibv.md, Sec. 3, 4, 6, 9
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

from benthic.experiments.m5.models import make_model
from benthic.ipp.ibv import (
    DEFAULT_IBV_CHUNK_SIZE,
    DEFAULT_IBV_N_REF,
    DEFAULT_IBV_TAU_SQ,
    IBVBeliefHook,
)
from benthic.ipp.loop import run_mission
from benthic.ipp.strategies import make_strategy
from benthic.ipp.world import IGNORE_LABEL, World

M5C_STRATEGIES: tuple[str, ...] = ("ibv_greedy", "ibv_v2", "bv_greedy")


class M5cMetricsHook:
    """``belief_hook`` wrapper adding Sec. 11.3 metrics and, for IBV strategies, ``extras['ibv']``.

    Records per refit ``ibv_realised = mean_j (1 - sum_k p_jk^2)`` and
    ``mcp = mean_j (1 - p_{j, y_true})`` over evaluation cells (valid & labelled), using the
    T=1 planning belief (M5c always plans at T=1, so it equals the reconstruction belief).
    """

    def __init__(self, ibv_hook: IBVBeliefHook | None) -> None:
        self.ibv_hook = ibv_hook
        self.ibv_realised: list[float] = []
        self.mcp: list[float] = []

    @property
    def refit_times_s(self) -> list[float]:
        return [] if self.ibv_hook is None else self.ibv_hook.refit_times_s

    def __call__(self, model, world, belief, refit_index):  # type: ignore[no-untyped-def]
        mask = world.valid & (world.labels != IGNORE_LABEL)
        probs = np.asarray(belief.probs[mask], dtype=np.float64)
        y = np.asarray(world.labels[mask], dtype=np.int64)
        if probs.shape[0] == 0:
            self.ibv_realised.append(float("nan"))
            self.mcp.append(float("nan"))
        else:
            self.ibv_realised.append(float(np.mean(1.0 - np.sum(probs * probs, axis=1))))
            self.mcp.append(float(np.mean(1.0 - probs[np.arange(y.size), y])))
        if self.ibv_hook is None:
            return {}
        return self.ibv_hook(model, world, belief, refit_index)


@dataclass(frozen=True)
class M5cRunJob:
    """Single self-contained M5c ``ibv_greedy`` mission job."""

    block: str
    window_id: str
    window: tuple[int, int, int, int]
    budget_m: float
    seed: int
    tau_sq: float
    n_ref: int
    chunk_size: int
    run_dir: Path
    config: dict[str, Any]
    overwrite: bool = False
    strategy: str = "ibv_greedy"


def execute_m5c_job(job: M5cRunJob) -> dict[str, Any]:
    """Execute one M5c GP ``ibv_greedy`` mission (CPU-only, thread-capped) with resume."""
    curve_path = job.run_dir / "curve.csv"
    traj_path = job.run_dir / "trajectory.npz"
    if curve_path.exists() and not job.overwrite:
        cdf = pd.read_csv(curve_path)
        return {
            "block": job.block,
            "window_id": job.window_id,
            "strategy": job.strategy,
            "budget_m": int(round(job.budget_m)),
            "seed": job.seed,
            "tau_sq": job.tau_sq,
            "skipped": True,
            "elapsed_s": 0.0,
            "final_nll": float(cdf.iloc[-1]["nll"]),
            "final_acc": float(cdf.iloc[-1]["acc"]),
            "n_refits": int(len(cdf)),
            "mean_ibv_s": float("nan"),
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

    if job.strategy not in M5C_STRATEGIES:
        raise ValueError(f"Unknown M5c strategy {job.strategy!r}.")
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
    )
    model = make_model("gp", cfg["models"], seed=job.seed)
    ibv_hook: IBVBeliefHook | None = None
    if job.strategy in ("ibv_greedy", "ibv_v2"):
        ibv_hook = IBVBeliefHook(
            n_ref=job.n_ref,
            tau_sq=job.tau_sq,
            seed=job.seed,
            chunk_size=job.chunk_size,
            version="v2" if job.strategy == "ibv_v2" else "v1",
        )
    hook = M5cMetricsHook(ibv_hook)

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
    if len(hook.mcp) != len(curve):
        raise RuntimeError(f"metrics rows {len(hook.mcp)} != curve rows {len(curve)}")
    curve["ibv_realised"] = hook.ibv_realised
    curve["mcp"] = hook.mcp
    ibv_times = np.asarray(hook.refit_times_s, dtype=np.float64)
    mean_ibv_s = float(np.mean(ibv_times)) if ibv_times.size > 0 else float("nan")

    # Atomic persistence strictly inside job.run_dir (M5c worktree)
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
        ibv_refit_times_s=ibv_times,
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
        "tau_sq": float(job.tau_sq),
        "n_ref": int(job.n_ref),
        "chunk_size": int(job.chunk_size),
        "elapsed_s": float(res.elapsed_s),
        "mean_ibv_s": mean_ibv_s,
    }
    with (job.run_dir / "config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(snap, fh, sort_keys=False)

    return {
        "block": job.block,
        "window_id": job.window_id,
        "strategy": job.strategy,
        "budget_m": int(round(job.budget_m)),
        "seed": job.seed,
        "tau_sq": job.tau_sq,
        "skipped": False,
        "elapsed_s": float(res.elapsed_s),
        "final_nll": float(res.curve.iloc[-1]["nll"]),
        "final_acc": float(res.curve.iloc[-1]["acc"]),
        "n_refits": int(res.n_refits),
        "mean_ibv_s": mean_ibv_s,
    }


def build_m5c_jobs(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    window_role: str = "eval",
    tau_sq_override: float | None = None,
    subdir_override: str | None = None,
    overwrite: bool = False,
    strategies: tuple[str, ...] = ("ibv_greedy",),
    window_ids: tuple[str, ...] | None = None,
) -> list[M5cRunJob]:
    """Build ordered M5c job list following Spec §9 layout.

    Layout: ``<output_dir>/runs/gp/<block>/<window_id>/ibv_greedy/b<B_max>/s<seed>/``.
    """
    base_dir = Path(config["output_dir"]) / (subdir_override or "runs")
    wins = windows_df[windows_df["role"] == window_role].reset_index(drop=True)
    if window_ids is not None:
        wins = wins[wins["window_id"].isin(window_ids)].reset_index(drop=True)
    b_max = max(float(b) for b in config["budgets_m"])
    b_max_int = int(round(b_max))
    seeds = [int(s) for s in config["seeds"]]
    ibv_cfg = config.get("ibv", {})
    tau_sq = float(
        ibv_cfg.get("tau_sq", DEFAULT_IBV_TAU_SQ) if tau_sq_override is None else tau_sq_override
    )
    n_ref = int(ibv_cfg.get("n_ref", DEFAULT_IBV_N_REF))
    chunk_size = int(ibv_cfg.get("chunk_size", DEFAULT_IBV_CHUNK_SIZE))

    jobs: list[M5cRunJob] = []
    for wrow in wins.itertuples(index=False):
        blk = str(wrow.block)
        wid = str(wrow.window_id)
        win_tuple = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
        for strat in strategies:
            for s in seeds:
                run_dir = base_dir / "gp" / blk / wid / strat / f"b{b_max_int}" / f"s{s}"
                jobs.append(
                    M5cRunJob(
                        block=blk,
                        window_id=wid,
                        window=win_tuple,
                        budget_m=b_max,
                        seed=s,
                        tau_sq=tau_sq,
                        n_ref=n_ref,
                        chunk_size=chunk_size,
                        run_dir=run_dir,
                        config=config,
                        overwrite=overwrite,
                        strategy=strat,
                    )
                )
    return jobs


def run_m5c_jobs_parallel(
    jobs: list[M5cRunJob],
    *,
    n_workers: int = 9,
) -> list[dict[str, Any]]:
    """Run M5c jobs sequentially (``n_workers <= 1``) or in a bounded CPU process pool."""
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    n_total = len(jobs)
    n_done = 0

    if n_workers <= 1:
        for job in jobs:
            res = execute_m5c_job(job)
            results.append(res)
            n_done += 1
            status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
            print(
                f"[{n_done}/{n_total}] {res['window_id']} {res['strategy']} b{res['budget_m']} "
                f"s{res['seed']} tau2={res['tau_sq']} {status} nll={res['final_nll']:.4f} "
                f"ibv/refit={res['mean_ibv_s']:.2f}s",
                flush=True,
            )
        return results

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        fmap = {pool.submit(execute_m5c_job, job): job for job in jobs}
        for fut in as_completed(fmap):
            res = fut.result()
            results.append(res)
            n_done += 1
            wall_m = (time.perf_counter() - t0) / 60.0
            status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
            print(
                f"[{n_done}/{n_total} | {wall_m:.1f}m] {res['window_id']} {res['strategy']} "
                f"b{res['budget_m']} s{res['seed']} tau2={res['tau_sq']} {status} "
                f"nll={res['final_nll']:.4f} ibv/refit={res['mean_ibv_s']:.2f}s",
                flush=True,
            )
    return results
