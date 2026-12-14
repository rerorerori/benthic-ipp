"""Parallel CPU mission runner with atomic persistence and resume support for M9.

# docs/specs/09-nav-drift.md, Sec. 4; AG-17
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
from benthic.ipp.drift import (
    DEFAULT_SIGMA_THETA_DEG_PER_SQRT_KM,
    DriftModel,
    PaddedLabelGrid,
)
from benthic.ipp.loop import run_mission, sample_initial_transect
from benthic.ipp.strategies import budget_matched_lane_spacing, make_strategy
from benthic.ipp.world import World

M9_STRATEGIES: tuple[str, ...] = ("lawnmower", "thesis_hybrid")


def kappa_tag(kappa: float) -> str:
    """Canonical directory tag for drift rate ``kappa`` (e.g. ``k0.001``, ``k0.005``)."""
    return f"k{float(kappa):g}"


@dataclass(frozen=True)
class M9RunJob:
    """Single self-contained M9 navigation-drift mission job."""

    kappa: float
    sigma_theta_deg_per_sqrt_km: float
    block: str
    window_id: str
    window: tuple[int, int, int, int]
    strategy: str
    budget_m: float
    seed: int
    run_dir: Path
    config: dict[str, Any]
    overwrite: bool = False


def execute_m9_job(job: M9RunJob) -> dict[str, Any]:
    """Execute one M9 GP mission under synthetic navigation drift (CPU, atomic resume)."""
    curve_path = job.run_dir / "curve.csv"
    traj_path = job.run_dir / "trajectory.npz"
    cfg_path = job.run_dir / "config.yaml"

    if curve_path.exists() and not job.overwrite:
        cdf = pd.read_csv(curve_path)
        snap = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        last = cdf.iloc[-1]
        n_lt = int(last.get("n_lost_true", 0))
        n_le = int(last.get("n_lost_est", 0))
        n_ev = int(last.get("n_obs_events", 0))
        att = n_lt + n_le + n_ev
        loss_rate = float(n_lt + n_le) / float(att) if att > 0 else 0.0
        return {
            "kappa": float(job.kappa),
            "block": job.block,
            "window_id": job.window_id,
            "strategy": job.strategy,
            "budget_m": int(round(job.budget_m)),
            "seed": job.seed,
            "skipped": True,
            "elapsed_s": float(snap.get("elapsed_s", 0.0)),
            "final_nll": float(last["nll"]),
            "final_acc": float(last["acc"]),
            "final_drift_m": float(last.get("drift_m", 0.0)),
            "n_lost_true": n_lt,
            "n_lost_est": n_le,
            "n_obs_events": n_ev,
            "loss_rate": loss_rate,
            "frac_mislabeled": float(last.get("frac_mislabeled", 0.0)),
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

    if job.strategy not in M9_STRATEGIES:
        raise ValueError(f"Unknown M9 strategy {job.strategy!r}.")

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
    model = make_model("gp", cfg["models"], seed=job.seed)
    drift_model = DriftModel(
        kappa=float(job.kappa),
        sigma_theta_deg_per_sqrt_km=float(job.sigma_theta_deg_per_sqrt_km),
        seed=job.seed,
    )
    true_label_grid = (
        PaddedLabelGrid.from_block_raster(proc_dir / job.block, job.window)
        if not drift_model.is_zero
        else None
    )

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
        drift_model=drift_model,
        true_label_grid=true_label_grid,
        output_dir=None,
    )

    curve = res.curve.copy()
    last = curve.iloc[-1]
    n_lt = int(last["n_lost_true"])
    n_le = int(last["n_lost_est"])
    n_ev = int(last["n_obs_events"])
    att = n_lt + n_le + n_ev
    loss_rate = float(n_lt + n_le) / float(att) if att > 0 else 0.0

    # Atomic persistence strictly inside job.run_dir
    job.run_dir.mkdir(parents=True, exist_ok=True)
    tmp_curve = job.run_dir / "curve.csv.tmp"
    curve.to_csv(tmp_curve, index=False)
    os.replace(tmp_curve, curve_path)

    tmp_traj = job.run_dir / "trajectory.tmp.npz"
    payload: dict[str, Any] = {
        "waypoints": res.waypoints,
        "observed_mask": res.observed_mask,
        "observed_labels": res.observed_labels,
        "n_refits": np.int64(res.n_refits),
        "elapsed_s": np.float64(res.elapsed_s),
    }
    if res.true_waypoints is not None:
        payload["true_waypoints"] = res.true_waypoints
    np.savez_compressed(tmp_traj, **payload)
    os.replace(tmp_traj, traj_path)

    snap = {
        "model": "gp",
        "kappa": float(job.kappa),
        "sigma_theta_deg_per_sqrt_km": float(job.sigma_theta_deg_per_sqrt_km),
        "block": job.block,
        "window_id": job.window_id,
        "window": list(job.window),
        "strategy": job.strategy,
        "budget_m": float(job.budget_m),
        "seed": job.seed,
        "lane_spacing_m": float(lane_spacing_m) if job.strategy == "lawnmower" else None,
        "elapsed_s": float(res.elapsed_s),
        "final_drift_m": float(last["drift_m"]),
        "n_lost_true": n_lt,
        "n_lost_est": n_le,
        "n_obs_events": n_ev,
        "loss_rate": loss_rate,
        "frac_mislabeled": float(last["frac_mislabeled"]),
    }
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(snap, fh, sort_keys=False)

    return {
        "kappa": float(job.kappa),
        "block": job.block,
        "window_id": job.window_id,
        "strategy": job.strategy,
        "budget_m": int(round(job.budget_m)),
        "seed": job.seed,
        "skipped": False,
        "elapsed_s": float(res.elapsed_s),
        "final_nll": float(last["nll"]),
        "final_acc": float(last["acc"]),
        "final_drift_m": float(last["drift_m"]),
        "n_lost_true": n_lt,
        "n_lost_est": n_le,
        "n_obs_events": n_ev,
        "loss_rate": loss_rate,
        "frac_mislabeled": float(last["frac_mislabeled"]),
        "n_refits": int(res.n_refits),
    }


def build_m9_jobs(
    config: dict[str, Any],
    windows_df: pd.DataFrame,
    *,
    window_role: str = "eval",
    kappas: Sequence[float] | None = None,
    strategies: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    lawnmower_budgets: Sequence[float] | None = None,
    subdir_override: str | None = None,
    overwrite: bool = False,
) -> list[M9RunJob]:
    """Build ordered M9 job list following AG-17 layout.

    Layout: ``<output_dir>/runs/gp/k<kappa>/<block>/<window_id>/<strategy>/b<B>/s<seed>/``.
    """
    base_dir = Path(config["output_dir"]) / (subdir_override or "runs")
    wins = windows_df[windows_df["role"] == window_role].reset_index(drop=True)
    drift_cfg = config.get("drift", {})
    kappa_list = [
        float(k) for k in (drift_cfg.get("kappas", [0.001, 0.005]) if kappas is None else kappas)
    ]
    sigma_theta = float(
        drift_cfg.get("sigma_theta_deg_per_sqrt_km", DEFAULT_SIGMA_THETA_DEG_PER_SQRT_KM)
    )
    strats = list(config.get("strategies", M9_STRATEGIES) if strategies is None else strategies)
    seed_list = [int(s) for s in (config["seeds"] if seeds is None else seeds)]
    all_budgets = [float(b) for b in config["budgets_m"]]
    b_max = max(all_budgets)
    lm_budgets = all_budgets if lawnmower_budgets is None else [float(b) for b in lawnmower_budgets]

    jobs: list[M9RunJob] = []
    for k_val in kappa_list:
        ktag = kappa_tag(k_val)
        for strat in strats:
            b_list = lm_budgets if strat == "lawnmower" else [b_max]
            for b_val in b_list:
                b_int = int(round(b_val))
                for wrow in wins.itertuples(index=False):
                    blk = str(wrow.block)
                    wid = str(wrow.window_id)
                    win_tuple = (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w))
                    for s in seed_list:
                        run_dir = base_dir / "gp" / ktag / blk / wid / strat / f"b{b_int}" / f"s{s}"
                        jobs.append(
                            M9RunJob(
                                kappa=k_val,
                                sigma_theta_deg_per_sqrt_km=sigma_theta,
                                block=blk,
                                window_id=wid,
                                window=win_tuple,
                                strategy=strat,
                                budget_m=b_val,
                                seed=s,
                                run_dir=run_dir,
                                config=config,
                                overwrite=overwrite,
                            )
                        )
    return jobs


def run_m9_jobs_parallel(
    jobs: list[M9RunJob],
    *,
    n_workers: int = 9,
    log_fn: Any = None,
) -> list[dict[str, Any]]:
    """Run M9 jobs sequentially (``n_workers <= 1``) or in a bounded CPU process pool."""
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
            res = execute_m9_job(job)
            results.append(res)
            n_done += 1
            status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
            _emit(
                f"[{n_done}/{n_total}] {kappa_tag(res['kappa'])} {res['window_id']} "
                f"{res['strategy']} b{res['budget_m']} s{res['seed']} {status} "
                f"nll={res['final_nll']:.4f} |e|={res['final_drift_m']:.1f}m "
                f"loss={100 * res['loss_rate']:.1f}% mis={100 * res['frac_mislabeled']:.1f}%"
            )
        return results

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        fmap = {pool.submit(execute_m9_job, job): job for job in jobs}
        for fut in as_completed(fmap):
            res = fut.result()
            results.append(res)
            n_done += 1
            wall_m = (time.perf_counter() - t0) / 60.0
            status = "SKIP" if res["skipped"] else f"{res['elapsed_s']:.1f}s"
            _emit(
                f"[{n_done}/{n_total} | {wall_m:.1f}m] {kappa_tag(res['kappa'])} "
                f"{res['window_id']} {res['strategy']} b{res['budget_m']} s{res['seed']} "
                f"{status} nll={res['final_nll']:.4f} |e|={res['final_drift_m']:.1f}m "
                f"loss={100 * res['loss_rate']:.1f}% mis={100 * res['frac_mislabeled']:.1f}%"
            )
    return results
