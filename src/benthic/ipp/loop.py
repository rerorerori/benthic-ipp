"""End-to-end IPP simulation loop, evaluation, and checkpoint/resume I/O.

Connects a :class:`World`, a :class:`Strategy`, and any
:class:`benthic.models.base.ProbClassifier` (M4 placeholder :class:`BootstrapLogistic`,
or M3 models in M5).

# Spec 04, Sec. 5
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from benthic.common.seed import make_rng
from benthic.ipp.strategies import Belief, Strategy, build_belief_from_model
from benthic.ipp.vehicle import (
    BUDGET_EPS,
    GEOM_EPS,
    VehicleState,
    make_initial_state,
    step_vehicle,
)
from benthic.ipp.world import IGNORE_LABEL, World
from benthic.models.base import ProbClassifier
from benthic.models.metrics import (
    DEFAULT_N_BINS,
    accuracy,
    brier,
    ece,
    macro_f1,
    nll,
)

INIT_MARGIN_FRAC: float = 0.1
INIT_OBS_SEED_OFFSET: int = 10_000
MISSION_OBS_SEED_OFFSET: int = 20_000
MAX_INIT_DIR_TRIES: int = 64
MAX_MISSION_STEPS: int = 100_000


@dataclass(frozen=True)
class MissionResult:
    """Result bundle produced by :func:`run_mission`."""

    strategy_name: str
    seed: int
    curve: pd.DataFrame
    waypoints: np.ndarray
    observed_mask: np.ndarray
    observed_labels: np.ndarray
    n_refits: int
    elapsed_s: float
    skipped: bool
    run_dir: Path | None


def sample_initial_transect(
    world: World,
    init_transect_m: float,
    seed: int,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Deterministically sample a shared starting point and initial straight transect.

    All strategies given the same ``(world, init_transect_m, seed)`` receive the exact
    same starting point and initial transect endpoint inside ``world`` bounds.
    """
    if init_transect_m < 0.0:
        raise ValueError(f"init_transect_m must be >= 0, got {init_transect_m}.")

    rng = make_rng(seed)
    x_pad = min(INIT_MARGIN_FRAC * world.width_m, 0.25 * world.width_m)
    y_pad = min(INIT_MARGIN_FRAC * world.height_m, 0.25 * world.height_m)

    x0 = float(rng.uniform(x_pad, max(x_pad, world.width_m - x_pad)))
    y0 = float(rng.uniform(y_pad, max(y_pad, world.height_m - y_pad)))
    start = world.clip_point(x0, y0)

    if init_transect_m <= GEOM_EPS:
        return start, start

    # Pick a random heading that stays within world bounds when possible
    best_end = start
    best_len = -1.0
    for _ in range(MAX_INIT_DIR_TRIES):
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        ex = start[0] + init_transect_m * float(np.cos(theta))
        ey = start[1] + init_transect_m * float(np.sin(theta))
        cx, cy = world.clip_point(ex, ey)
        seg_len = float(np.hypot(cx - start[0], cy - start[1]))
        if seg_len >= init_transect_m - 1e-6:
            return start, (cx, cy)
        if seg_len > best_len:
            best_len = seg_len
            best_end = (cx, cy)

    return start, best_end


def _evaluate_belief(
    belief: Belief,
    world: World,
    state: VehicleState,
    ece_bins: int,
) -> dict[str, float | int]:
    """Evaluate ``belief`` against ``world.labels`` on all valid and unobserved cells."""
    valid_mask = world.valid & (world.labels != IGNORE_LABEL)
    unobs_mask = valid_mask & (~state.observed_mask)

    probs_all = belief.probs[valid_mask]
    y_all = world.labels[valid_mask]

    row: dict[str, float | int] = {
        "dist_m": float(state.total_distance_m),
        "n_obs": int(state.n_observed),
        "acc": accuracy(probs_all, y_all),
        "macro_f1": macro_f1(probs_all, y_all, K=world.n_classes),
        "nll": nll(probs_all, y_all),
        "brier": brier(probs_all, y_all),
        "ece": ece(probs_all, y_all, n_bins=ece_bins),
    }

    if np.any(unobs_mask):
        probs_unobs = belief.probs[unobs_mask]
        y_unobs = world.labels[unobs_mask]
        row["acc_unobs"] = accuracy(probs_unobs, y_unobs)
        row["nll_unobs"] = nll(probs_unobs, y_unobs)
        row["macro_f1_unobs"] = macro_f1(probs_unobs, y_unobs, K=world.n_classes)
        row["brier_unobs"] = brier(probs_unobs, y_unobs)
        row["ece_unobs"] = ece(probs_unobs, y_unobs, n_bins=ece_bins)
    else:
        row["acc_unobs"] = float("nan")
        row["nll_unobs"] = float("nan")
        row["macro_f1_unobs"] = float("nan")
        row["brier_unobs"] = float("nan")
        row["ece_unobs"] = float("nan")

    obs_labels = state.observed_labels[state.observed_mask]
    counts = np.bincount(obs_labels, minlength=world.n_classes)
    for k in range(world.n_classes):
        row[f"obs_class_{k}"] = int(counts[k])

    return row


def _fit_and_build_belief(
    model: ProbClassifier,
    world: World,
    state: VehicleState,
    n_samples: int,
    batch_size: int,
) -> Belief:
    """Fit ``model`` from scratch on all observed cells and compute full-grid belief."""
    obs_rows, obs_cols = np.nonzero(state.observed_mask)
    x_obs = world.features[obs_rows, obs_cols]
    y_obs = state.observed_labels[obs_rows, obs_cols]
    model.fit(x_obs, y_obs)
    return build_belief_from_model(
        model=model,
        world=world,
        n_samples=n_samples,
        batch_size=batch_size,
    )


def run_mission(
    world: World,
    strategy: Strategy,
    model: ProbClassifier,
    *,
    budget_m: float,
    init_transect_m: float,
    obs_radius_m: float,
    refit_every_m: float,
    n_samples: int,
    batch_size: int,
    seed: int,
    obs_flip_prob: float = 0.0,
    ece_bins: int = DEFAULT_N_BINS,
    start_override: tuple[float, float] | None = None,
    output_dir: str | Path | None = None,
    exp_name: str = "ipp_run",
    config_snapshot: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    exact_refit: bool = False,
) -> MissionResult:
    """Execute one complete IPP mission and optionally persist/resume outputs.

    Outputs saved under ``<output_dir>/<exp_name>/<strategy.name>_seed<seed>/``:
        - ``curve.csv``
        - ``trajectory.npz``
        - ``config.yaml`` (when ``config_snapshot`` is provided)

    If ``curve.csv`` already exists and ``overwrite`` is ``False``, the run is skipped
    and loaded from disk (resume support).

    # Spec 04, Sec. 5
    """
    if budget_m < 0.0:
        raise ValueError(f"budget_m must be >= 0, got {budget_m}.")
    if refit_every_m <= 0.0:
        raise ValueError(f"refit_every_m must be positive, got {refit_every_m}.")

    run_dir: Path | None = None
    if output_dir is not None:
        run_dir = Path(output_dir) / exp_name / f"{strategy.name}_seed{int(seed)}"
        curve_path = run_dir / "curve.csv"
        traj_path = run_dir / "trajectory.npz"
        if curve_path.exists() and not overwrite:
            curve_df = pd.read_csv(curve_path)
            if traj_path.exists():
                with np.load(traj_path) as data:
                    waypoints = np.asarray(data["waypoints"], dtype=np.float64)
                    obs_mask = np.asarray(data["observed_mask"], dtype=bool)
                    obs_labels = np.asarray(data["observed_labels"], dtype=np.int64)
                    n_refits = int(data["n_refits"])
                    elapsed_s = float(data["elapsed_s"])
            else:
                waypoints = np.empty((0, 2), dtype=np.float64)
                obs_mask = np.zeros((world.height, world.width), dtype=bool)
                obs_labels = np.full((world.height, world.width), IGNORE_LABEL, dtype=np.int64)
                n_refits = len(curve_df)
                elapsed_s = 0.0
            return MissionResult(
                strategy_name=strategy.name,
                seed=int(seed),
                curve=curve_df,
                waypoints=waypoints,
                observed_mask=obs_mask,
                observed_labels=obs_labels,
                n_refits=n_refits,
                elapsed_s=elapsed_s,
                skipped=True,
                run_dir=run_dir,
            )

    t0 = time.perf_counter()

    # 1) Shared start and initial straight transect
    if start_override is not None:
        start = world.clip_point(start_override[0], start_override[1])
        init_end = start
    else:
        start, init_end = sample_initial_transect(
            world=world,
            init_transect_m=init_transect_m,
            seed=seed,
        )

    state = make_initial_state(start=start, budget_m=budget_m, world=world)
    init_obs_rng = make_rng(int(seed) + INIT_OBS_SEED_OFFSET)
    step_vehicle(
        state=state,
        target=init_end,
        world=world,
        obs_radius_m=obs_radius_m,
        obs_flip_prob=obs_flip_prob,
        rng=init_obs_rng,
    )

    # 2) Initial model fit & evaluation
    records: list[dict[str, float | int]] = []
    belief = _fit_and_build_belief(
        model=model,
        world=world,
        state=state,
        n_samples=n_samples,
        batch_size=batch_size,
    )
    n_refits = 1
    records.append(_evaluate_belief(belief=belief, world=world, state=state, ece_bins=ece_bins))

    # 3) Main planning & sensing loop until budget exhausted
    mission_obs_rng = make_rng(int(seed) + MISSION_OBS_SEED_OFFSET)
    dist_since_refit = 0.0
    next_exact_refit_m = (
        np.floor((state.total_distance_m + BUDGET_EPS) / refit_every_m) + 1.0
    ) * refit_every_m
    steps_taken = 0

    while state.remaining_budget_m > BUDGET_EPS and steps_taken < MAX_MISSION_STEPS:
        target = strategy.next_waypoint(state, world, belief)
        if not exact_refit:
            step = step_vehicle(
                state=state,
                target=target,
                world=world,
                obs_radius_m=obs_radius_m,
                obs_flip_prob=obs_flip_prob,
                rng=mission_obs_rng,
            )
            steps_taken += 1
            if step.distance_m <= GEOM_EPS:
                break

            dist_since_refit += step.distance_m
            budget_done = state.remaining_budget_m <= BUDGET_EPS
            if dist_since_refit >= refit_every_m - BUDGET_EPS or budget_done:
                belief = _fit_and_build_belief(
                    model=model,
                    world=world,
                    state=state,
                    n_samples=n_samples,
                    batch_size=batch_size,
                )
                n_refits += 1
                records.append(
                    _evaluate_belief(belief=belief, world=world, state=state, ece_bins=ece_bins)
                )
                dist_since_refit = 0.0
        else:
            # Split segment at every exact k * refit_every_m threshold crossed along [pos, target].
            # The strategy decision for `target` does not change; updated belief is used on the
            # next waypoint selection (docs/specs/05-experiments.md §4).
            moved_any = False
            while state.remaining_budget_m > BUDGET_EPS:
                dx = target[0] - state.x
                dy = target[1] - state.y
                rem_seg = float(np.hypot(dx, dy))
                if rem_seg <= GEOM_EPS:
                    break
                dist_to_thresh = next_exact_refit_m - state.total_distance_m
                if rem_seg >= dist_to_thresh - BUDGET_EPS and dist_to_thresh <= (
                    state.remaining_budget_m + BUDGET_EPS
                ):
                    frac = max(0.0, min(1.0, dist_to_thresh / rem_seg))
                    sub_target = (state.x + frac * dx, state.y + frac * dy)
                    step = step_vehicle(
                        state=state,
                        target=sub_target,
                        world=world,
                        obs_radius_m=obs_radius_m,
                        obs_flip_prob=obs_flip_prob,
                        rng=mission_obs_rng,
                    )
                    if step.distance_m > GEOM_EPS:
                        moved_any = True
                    belief = _fit_and_build_belief(
                        model=model,
                        world=world,
                        state=state,
                        n_samples=n_samples,
                        batch_size=batch_size,
                    )
                    n_refits += 1
                    records.append(
                        _evaluate_belief(belief=belief, world=world, state=state, ece_bins=ece_bins)
                    )
                    next_exact_refit_m += refit_every_m
                else:
                    step = step_vehicle(
                        state=state,
                        target=target,
                        world=world,
                        obs_radius_m=obs_radius_m,
                        obs_flip_prob=obs_flip_prob,
                        rng=mission_obs_rng,
                    )
                    if step.distance_m > GEOM_EPS:
                        moved_any = True
                    if state.remaining_budget_m <= BUDGET_EPS:
                        belief = _fit_and_build_belief(
                            model=model,
                            world=world,
                            state=state,
                            n_samples=n_samples,
                            batch_size=batch_size,
                        )
                        n_refits += 1
                        records.append(
                            _evaluate_belief(
                                belief=belief, world=world, state=state, ece_bins=ece_bins
                            )
                        )
                    break
            steps_taken += 1
            if not moved_any:
                break

    elapsed_s = time.perf_counter() - t0
    curve_df = pd.DataFrame.from_records(records)
    waypoints_arr = np.asarray(state.waypoints, dtype=np.float64)

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        curve_df.to_csv(run_dir / "curve.csv", index=False)
        np.savez_compressed(
            run_dir / "trajectory.npz",
            waypoints=waypoints_arr,
            observed_mask=state.observed_mask,
            observed_labels=state.observed_labels,
            n_refits=np.int64(n_refits),
            elapsed_s=np.float64(elapsed_s),
            total_distance_m=np.float64(state.total_distance_m),
        )
        if config_snapshot is not None:
            with (run_dir / "config.yaml").open("w", encoding="utf-8") as fh:
                yaml.safe_dump(dict(config_snapshot), fh, sort_keys=False, allow_unicode=True)

    return MissionResult(
        strategy_name=strategy.name,
        seed=int(seed),
        curve=curve_df,
        waypoints=waypoints_arr,
        observed_mask=state.observed_mask.copy(),
        observed_labels=state.observed_labels.copy(),
        n_refits=n_refits,
        elapsed_s=elapsed_s,
        skipped=False,
        run_dir=run_dir,
    )
