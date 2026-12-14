"""Parallel CPU mission runner with atomic persistence and resume support for M8.

Reuses M5's model/window infrastructure read-only without modifying M5/M5b/M5c/M6/M7 code.

# docs/specs/08-learned-features.md, Sec. 2-4; AG-16
"""

from __future__ import annotations

import math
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
from benthic.ipp.feature_sets import DEFAULT_SSL_FILENAME, load_world_for_feature_set
from benthic.ipp.loop import run_mission, sample_initial_transect
from benthic.ipp.strategies import (
    Belief,
    budget_matched_lane_spacing,
    make_strategy,
)
from benthic.ipp.world import World
from benthic.models.base import ProbClassifier

M8_STRATEGIES: tuple[str, ...] = ("lawnmower", "thesis_hybrid", "entropy_greedy")


class _TimedClassifierWrapper:
    """Thin wrapper timing ``model.fit`` calls without altering RNG or predictions."""

    def __init__(self, inner: ProbClassifier) -> None:
        self._inner = inner
        self.refit_times_s: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> _TimedClassifierWrapper:
        t0 = time.perf_counter()
        self._inner.fit(X, y)
        self.refit_times_s.append(time.perf_counter() - t0)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._inner.predict_proba(X)

    def predict_proba_samples(self, X: np.ndarray, n_samples: int) -> np.ndarray:
        return self._inner.predict_proba_samples(X, n_samples=n_samples)


class M8RefitTimerHook:
    """``belief_hook`` snapshotting cumulative mean refit time ``t_refit_mean_s``."""

    def __init__(self, timed_model: _TimedClassifierWrapper) -> None:
        self.timed_model = timed_model
        self.t_refit_mean_s: list[float] = []

    def __call__(
        self,
        model: ProbClassifier,
        world: World,
        belief: Belief,
        refit_index: int,
    ) -> dict[str, np.ndarray]:
        del model, world, belief, refit_index
        times = self.timed_model.refit_times_s
        self.t_refit_mean_s.append(float(np.mean(times)) if times else float("nan"))
        return {}


@dataclass(frozen=True)
class M8RunJob:
    """Single self-contained M8 mission job."""

    feature_set: str
    block: str
    window_id: str
    window: tuple[int, int, int, int]
    strategy: str
    budget_m: float
    seed: int
    run_dir: Path
    config: dict[str, Any]
    intersect_ssl_valid: bool = False
    overwrite: bool = False


def execute_m8_job(job: M8RunJob) -> dict[str, Any]:
    """Execute one M8 GP mission (CPU-only, thread-capped) with atomic resume."""
    curve_path = job.run_dir / "curve.csv"
    traj_path = job.run_dir / "trajectory.npz"
    cfg_path = job.run_dir / "config.yaml"

    if curve_path.exists() and not job.overwrite:
        cdf = pd.read_csv(curve_path)
        snap = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        return {
            "feature_set": job.feature_set,
            "block": job.block,
            "window_id": job.window_id,
            "strategy": job.strategy,
            "budget_m": int(round(job.budget_m)),
            "seed": job.seed,
            "skipped": True,
            "elapsed_s": float(snap.get("elapsed_s", 0.0)),
            "mean_refit_s": float(snap.get("mean_refit_s", float("nan"))),
            "final_nll": float(cdf.iloc[-1]["nll"]),
            "final_acc": float(cdf.iloc[-1]["acc"]),
            "n_refits": int(len(cdf)),
            "n_dropped": int(snap.get("n_dropped", 0)),
        }

    torch_threads = int(job.config.get("runtime", {}).get("torch_threads", 2))
    torch.set_num_threads(max(1, torch_threads))

    cfg = job.config
    proc_dir = Path(cfg["processed_dir"])
    mission_cfg = cfg["mission"]
    ssl_filename = str(cfg.get("ssl_filename", DEFAULT_SSL_FILENAME))

    load_fset = "H" if job.feature_set == "H_intersect" else job.feature_set
    use_inter = job.intersect_ssl_valid or (job.feature_set == "H_intersect")
    world, mask_stats = load_world_for_feature_set(
        proc_dir / job.block,
        feature_set=load_fset,
        window=job.window,
        feature_bands=cfg.get("feature_bands"),
        n_classes=int(cfg["n_classes"]),
        ssl_filename=ssl_filename,
        intersect_ssl_valid=use_inter,
    )

    if job.strategy not in M8_STRATEGIES:
        raise ValueError(f"Unknown M8 strategy {job.strategy!r}.")

    lane_spacing_m = 200.0
    if job.strategy == "lawnmower":
        _start, init_end = sample_initial_transect(
            world,
            init_transect_m=float(mission_cfg["init_transect_m"]),
            seed=job.seed,
        )
        rem_m = float(job.budget_m) - float(mission_cfg["init_transect_m"])
        lane_spacing_m = budget_matched_lane_spacing(
            world=world,
            start_xy=init_end,
            remaining_m=rem_m,
            obs_radius_m=float(mission_cfg["obs_radius_m"]),
            tol_m=float(mission_cfg.get("lane_spacing_tol_m", 1.0)),
        )

    strategy = make_strategy(
        job.strategy,
        step_m=float(mission_cfg["step_m"]),
        n_candidates=int(mission_cfg["n_candidates"]),
        obs_radius_m=float(mission_cfg["obs_radius_m"]),
        lane_spacing_m=lane_spacing_m,
        replan_m=float(mission_cfg["replan_m"]),
        goal_block_m=float(mission_cfg["goal_block_m"]),
        goal_len_m=float(mission_cfg["goal_len_m"]),
        seed=job.seed,
    )

    base_model = make_model("gp", cfg["models"], seed=job.seed)
    timed_model = _TimedClassifierWrapper(base_model)
    hook = M8RefitTimerHook(timed_model)

    res = run_mission(
        world=world,
        strategy=strategy,
        model=timed_model,  # type: ignore[arg-type]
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
    if len(hook.t_refit_mean_s) != len(curve):
        raise RuntimeError(
            f"t_refit_mean_s length {len(hook.t_refit_mean_s)} != curve rows {len(curve)}"
        )
    curve["t_refit_mean_s"] = hook.t_refit_mean_s

    final_nll = float(curve.iloc[-1]["nll"])
    if not math.isfinite(final_nll):
        raise RuntimeError(
            f"Non-finite final NLL ({final_nll}) for {job.feature_set}/{job.window_id}/"
            f"{job.strategy}/b{int(job.budget_m)}/s{job.seed}"
        )

    refit_times = np.asarray(timed_model.refit_times_s, dtype=np.float64)
    mean_refit_s = float(np.mean(refit_times)) if refit_times.size > 0 else float("nan")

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
        refit_times_s=refit_times,
    )
    os.replace(tmp_traj, traj_path)

    snap = {
        "model": "gp",
        "feature_set": job.feature_set,
        "n_features": int(world.n_features),
        "block": job.block,
        "window_id": job.window_id,
        "window": list(job.window),
        "strategy": job.strategy,
        "budget_m": float(job.budget_m),
        "seed": job.seed,
        "lane_spacing_m": float(lane_spacing_m) if job.strategy == "lawnmower" else None,
        "intersect_ssl_valid": bool(job.intersect_ssl_valid),
        "elapsed_s": float(res.elapsed_s),
        "mean_refit_s": mean_refit_s,
        **mask_stats,
    }
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(snap, fh, sort_keys=False)

    return {
        "feature_set": job.feature_set,
        "block": job.block,
        "window_id": job.window_id,
        "strategy": job.strategy,
        "budget_m": int(round(job.budget_m)),
        "seed": job.seed,
        "skipped": False,
        "elapsed_s": float(res.elapsed_s),
        "mean_refit_s": mean_refit_s,
        "final_nll": final_nll,
        "final_acc": float(curve.iloc[-1]["acc"]),
        "n_refits": int(res.n_refits),
        "n_dropped": int(mask_stats["n_dropped"]),
    }


def build_m8_jobs(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    window_role: str = "eval",
    feature_sets: Sequence[str] | None = None,
    strategies: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    lawnmower_budgets: Sequence[float] | None = None,
    window_ids: Sequence[str] | None = None,
    intersect_ssl_valid: bool = False,
    subdir_override: str | None = None,
    overwrite: bool = False,
) -> list[M8RunJob]:
    """Build ordered M8 job list following AG-16 layout.

    Layout: ``<output_dir>/runs/gp/<set>/<block>/<window_id>/<strategy>/b<B>/s<seed>/``.
    """
    base_dir = Path(config["output_dir"]) / (subdir_override or "runs")
    wins = windows_df[windows_df["role"] == window_role].reset_index(drop=True)
    if window_ids is not None:
        wins = wins[wins["window_id"].isin(window_ids)].reset_index(drop=True)

    fsets = list(config.get("feature_sets", ["Z", "HZ"]) if feature_sets is None else feature_sets)
    strats = list(config.get("strategies", M8_STRATEGIES) if strategies is None else strategies)
    seed_list = [int(s) for s in (config["seeds"] if seeds is None else seeds)]
    all_budgets = [float(b) for b in config["budgets_m"]]
    b_max = max(all_budgets)
    lm_budgets = all_budgets if lawnmower_budgets is None else [float(b) for b in lawnmower_budgets]

    jobs: list[M8RunJob] = []
    for fset in fsets:
        for strat in strats:
            b_list = lm_budgets if strat == "lawnmower" else [b_max]
            for b_val in b_list:
                b_int = int(round(b_val))
                for wrow in wins.itertuples(index=False):
                    blk = str(wrow.block)
                    wid = str(wrow.window_id)
                    win_tuple = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
                    for s in seed_list:
                        run_dir = base_dir / "gp" / fset / blk / wid / strat / f"b{b_int}" / f"s{s}"
                        jobs.append(
                            M8RunJob(
                                feature_set=fset,
                                block=blk,
                                window_id=wid,
                                window=win_tuple,
                                strategy=strat,
                                budget_m=b_val,
                                seed=s,
                                run_dir=run_dir,
                                config=config,
                                intersect_ssl_valid=intersect_ssl_valid,
                                overwrite=overwrite,
                            )
                        )
    return jobs


def run_m8_jobs_parallel(
    jobs: list[M8RunJob],
    *,
    n_workers: int = 9,
    log_fn: Any = None,
) -> list[dict[str, Any]]:
    """Run M8 jobs sequentially (``n_workers <= 1``) or in a bounded CPU process pool."""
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
            res = execute_m8_job(job)
            results.append(res)
            n_done += 1
            status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
            _emit(
                f"[{n_done}/{n_total}] {res['feature_set']} {res['window_id']} {res['strategy']} "
                f"b{res['budget_m']} s{res['seed']} {status} nll={res['final_nll']:.4f} "
                f"refit={res['mean_refit_s']:.2f}s"
            )
        return results

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        fmap = {pool.submit(execute_m8_job, job): job for job in jobs}
        for fut in as_completed(fmap):
            res = fut.result()
            results.append(res)
            n_done += 1
            wall_m = (time.perf_counter() - t0) / 60.0
            status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
            _emit(
                f"[{n_done}/{n_total} | {wall_m:.1f}m] {res['feature_set']} {res['window_id']} "
                f"{res['strategy']} b{res['budget_m']} s{res['seed']} {status} "
                f"nll={res['final_nll']:.4f} refit={res['mean_refit_s']:.2f}s"
            )
    return results
