"""End-to-end IPP simulation loop, evaluation, and checkpoint/resume I/O.

Connects a :class:`World`, a :class:`Strategy`, and any
:class:`benthic.models.base.ProbClassifier` (M4 placeholder :class:`BootstrapLogistic`,
or M3 models in M5).

# Spec 04, Sec. 5
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from benthic.common.seed import make_rng
from benthic.ipp.drift import DriftModel, DriftTracker, PaddedLabelGrid, step_vehicle_with_drift
from benthic.ipp.strategies import (
    Belief,
    Strategy,
    build_belief_from_samples,
    sample_grid_from_model,
)
from benthic.ipp.vehicle import (
    BUDGET_EPS,
    GEOM_EPS,
    StepResult,
    VehicleState,
    make_initial_state,
    step_vehicle,
)
from benthic.ipp.world import IGNORE_LABEL, World
from benthic.models.base import ProbClassifier
from benthic.models.calibration import (
    DEFAULT_T_GRID,
    SAMPLE_CLIP_EPS,
    search_temperature_grid,
)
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
RHO_SEED_OFFSET: int = 30_000
MAX_INIT_DIR_TRIES: int = 64
MAX_MISSION_STEPS: int = 100_000
DEFAULT_RECAL_EVERY_M: float = 1000.0
DEFAULT_RECAL_SEG_M: float = 250.0
DEFAULT_RECAL_N_FOLDS: int = 3
DEFAULT_RECAL_MIN_FOLD_OBS: int = 20
DEFAULT_RHO_MAX_CELLS: int = 5000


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
    true_waypoints: np.ndarray | None = None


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


def assign_cv_folds(
    first_obs_dists: np.ndarray,
    *,
    seg_m: float = DEFAULT_RECAL_SEG_M,
    n_folds: int = DEFAULT_RECAL_N_FOLDS,
) -> np.ndarray:
    """Assign observed cells to round-robin trajectory-segment CV folds.

    Divides first-observed distances into ``seg_m``-wide segments (including the
    initial transect at distance 0) and assigns segments round-robin ``0, 1, ..., K-1``.

    # docs/specs/05b-calibration.md, Sec. 4.1
    """
    if seg_m <= 0.0:
        raise ValueError(f"seg_m must be positive, got {seg_m}.")
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")
    dists = np.asarray(first_obs_dists, dtype=np.float64)
    seg_idx = np.floor(np.maximum(dists, 0.0) / float(seg_m)).astype(np.int64)
    return seg_idx % int(n_folds)


def _record_first_obs_dists(
    first_obs_dist: np.ndarray,
    step: StepResult,
    dist_before: float,
    world: World,
) -> None:
    """Record first-observed trajectory distance for newly revealed cells along ``step``."""
    if step.new_rows.size == 0:
        return
    if step.distance_m <= GEOM_EPS:
        first_obs_dist[step.new_rows, step.new_cols] = float(dist_before)
        return

    x1, y1 = step.start
    x2, y2 = step.end
    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy
    cx = (step.new_cols.astype(np.float64) + 0.5) * world.cell_m
    cy = (step.new_rows.astype(np.float64) + 0.5) * world.cell_m
    t_proj = np.clip(((cx - x1) * dx + (cy - y1) * dy) / seg_len_sq, 0.0, 1.0)
    first_obs_dist[step.new_rows, step.new_cols] = float(dist_before) + t_proj * float(
        step.distance_m
    )


def _clone_unfitted_model(model: ProbClassifier) -> ProbClassifier:
    """Instantiate a fresh unfitted copy of ``model`` with identical hyperparameters & seed."""
    from benthic.ipp.reference_model import BootstrapLogistic
    from benthic.models.edl import EDLClassifier
    from benthic.models.ensemble import DeepEnsemble
    from benthic.models.gp import SparseGPClassifier
    from benthic.models.logistic import LogisticBaseline

    if isinstance(model, SparseGPClassifier):
        return SparseGPClassifier(
            n_classes=model.n_classes,
            n_inducing=model.n_inducing,
            epochs=model.epochs,
            lr=model.lr,
            train_batch_size=model.train_batch_size,
            n_mc_samples=model.n_mc_samples,
            num_likelihood_samples=model.num_likelihood_samples,
            learn_inducing_locations=model.learn_inducing_locations,
            kmeans_n_init=model.kmeans_n_init,
            batch_size=model.batch_size,
            device=str(model.device),
            seed=model.seed,
        )
    if isinstance(model, DeepEnsemble):
        return DeepEnsemble(
            n_classes=model.n_classes,
            n_members=model.n_members,
            hidden_dims=model.hidden_dims,
            epochs=model.epochs,
            lr=model.lr,
            weight_decay=model.weight_decay,
            train_batch_size=model.train_batch_size,
            batch_size=model.batch_size,
            device=str(model.device),
            seed=model.seed,
        )
    if isinstance(model, EDLClassifier):
        return EDLClassifier(
            n_classes=model.n_classes,
            hidden_dims=model.hidden_dims,
            epochs=model.epochs,
            lr=model.lr,
            weight_decay=model.weight_decay,
            train_batch_size=model.train_batch_size,
            batch_size=model.batch_size,
            device=str(model.device),
            seed=model.seed,
        )
    if isinstance(model, BootstrapLogistic):
        return BootstrapLogistic(
            n_classes=model.n_classes,
            n_members=model.n_members,
            c_reg=model.c_reg,
            max_iter=model.max_iter,
            seed=model.seed,
        )
    if isinstance(model, LogisticBaseline):
        return LogisticBaseline(
            n_classes=model.n_classes,
            C=model.C,
            max_iter=model.max_iter,
            seed=model.seed,
        )
    raise TypeError(
        f"Cannot clone model of type {type(model).__name__}; pass model_factory explicitly."
    )


def _run_cv_recalibration(
    model: ProbClassifier,
    *,
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    d_obs: np.ndarray,
    n_classes: int,
    n_samples: int,
    batch_size: int,
    t_grid: np.ndarray,
    seg_m: float,
    n_folds: int,
    min_fold_obs: int,
    model_factory: Callable[[], ProbClassifier] | None,
) -> tuple[float | None, bool]:
    """Run in-mission K-fold trajectory-segment CV to select ``T_cv``.

    # docs/specs/05b-calibration.md, Sec. 4.1

    Returns:
        ``(t_cv, skipped)``. When ``skipped`` is ``True``, ``t_cv`` is ``None`` and
        the caller preserves the previous temperature.
    """
    folds = assign_cv_folds(d_obs, seg_m=seg_m, n_folds=n_folds)
    for f in range(n_folds):
        val_mask = folds == f
        tr_mask = ~val_mask
        if int(np.sum(val_mask)) < min_fold_obs:
            return None, True
        if np.unique(y_obs[tr_mask]).size < n_classes:
            return None, True

    oof_samples_list: list[np.ndarray] = []
    oof_labels_list: list[np.ndarray] = []
    for f in range(n_folds):
        val_mask = folds == f
        tr_mask = ~val_mask
        fold_model = model_factory() if model_factory is not None else _clone_unfitted_model(model)
        fold_model.fit(x_obs[tr_mask], y_obs[tr_mask])

        x_val = x_obs[val_mask]
        n_val = x_val.shape[0]
        val_samples = np.empty((n_samples, n_val, n_classes), dtype=np.float64)
        for start in range(0, n_val, batch_size):
            end = min(start + batch_size, n_val)
            val_samples[:, start:end, :] = np.asarray(
                fold_model.predict_proba_samples(x_val[start:end], n_samples=n_samples),
                dtype=np.float64,
            )
        oof_samples_list.append(val_samples)
        oof_labels_list.append(y_obs[val_mask])

    oof_samples = np.concatenate(oof_samples_list, axis=1)
    oof_labels = np.concatenate(oof_labels_list, axis=0)
    t_cv = search_temperature_grid(oof_samples, oof_labels, t_grid=t_grid)
    return t_cv, False


def _compute_rho_ent_err(
    belief_plan: Belief,
    world: World,
    unobs_mask: np.ndarray,
    *,
    rng: np.random.Generator,
    max_cells: int = DEFAULT_RHO_MAX_CELLS,
) -> float:
    """Spearman correlation between planning entropy and per-cell log loss on unobserved cells.

    # docs/specs/05b-calibration.md, Sec. 5
    """
    ur, uc = np.nonzero(unobs_mask)
    n_unobs = ur.size
    if n_unobs < 2:
        return float("nan")
    if n_unobs > max_cells:
        idx = rng.choice(n_unobs, size=max_cells, replace=False)
        ur = ur[idx]
        uc = uc[idx]

    ent = belief_plan.entropy[ur, uc]
    probs = belief_plan.probs[ur, uc]
    y_u = world.labels[ur, uc]
    p_true = np.clip(probs[np.arange(ur.size), y_u], SAMPLE_CLIP_EPS, 1.0)
    cell_nll = -np.log(p_true)

    if np.all(ent == ent[0]) or np.all(cell_nll == cell_nll[0]):
        return float("nan")
    res = spearmanr(ent, cell_nll)
    val = float(res.statistic)
    return val if math.isfinite(val) else float("nan")


def _evaluate_beliefs(
    belief_recon: Belief,
    belief_plan: Belief,
    world: World,
    state: VehicleState,
    *,
    ece_bins: int,
    t_plan: float,
    t_oracle: float,
    t_cv: float,
    recal_skipped: int,
    is_cv_mode: bool,
    rho_rng: np.random.Generator,
    rho_max_cells: int,
    model: ProbClassifier,
) -> dict[str, float | int]:
    """Evaluate ``belief_recon`` (T=1) and ``belief_plan`` (T_plan) on all & unobserved cells."""
    valid_mask = world.valid & (world.labels != IGNORE_LABEL)
    unobs_mask = valid_mask & (~state.observed_mask)

    probs_all = belief_recon.probs[valid_mask]
    y_all = world.labels[valid_mask]

    acc_val = accuracy(probs_all, y_all)
    mf1_val = macro_f1(probs_all, y_all, K=world.n_classes)
    nll_val = nll(probs_all, y_all)
    brier_val = brier(probs_all, y_all)
    ece_val = ece(probs_all, y_all, n_bins=ece_bins)

    row: dict[str, float | int] = {
        "dist_m": float(state.total_distance_m),
        "n_obs": int(state.n_observed),
        "acc": acc_val,
        "macro_f1": mf1_val,
        "nll": nll_val,
        "brier": brier_val,
        "ece": ece_val,
    }

    if np.any(unobs_mask):
        probs_unobs = belief_recon.probs[unobs_mask]
        y_unobs = world.labels[unobs_mask]
        nll_unobs_val = nll(probs_unobs, y_unobs)
        row["acc_unobs"] = accuracy(probs_unobs, y_unobs)
        row["nll_unobs"] = nll_unobs_val
        row["macro_f1_unobs"] = macro_f1(probs_unobs, y_unobs, K=world.n_classes)
        row["brier_unobs"] = brier(probs_unobs, y_unobs)
        row["ece_unobs"] = ece(probs_unobs, y_unobs, n_bins=ece_bins)
    else:
        nll_unobs_val = float("nan")
        row["acc_unobs"] = float("nan")
        row["nll_unobs"] = float("nan")
        row["macro_f1_unobs"] = float("nan")
        row["brier_unobs"] = float("nan")
        row["ece_unobs"] = float("nan")

    obs_labels = state.observed_labels[state.observed_mask]
    counts = np.bincount(obs_labels, minlength=world.n_classes)
    for k in range(world.n_classes):
        row[f"obs_class_{k}"] = int(counts[k])

    # M5b columns (docs/specs/05b-calibration.md, Sec. 5 & Sec. 4.3)
    if float(t_plan) == 1.0:
        nll_plan_val = nll_val
        ece_plan_val = ece_val
    else:
        probs_plan_all = belief_plan.probs[valid_mask]
        nll_plan_val = nll(probs_plan_all, y_all)
        ece_plan_val = ece(probs_plan_all, y_all, n_bins=ece_bins)

    row["nll_recon"] = nll_val
    row["ece_recon"] = ece_val
    row["acc_recon"] = acc_val
    row["nll_plan"] = nll_plan_val
    row["ece_plan"] = ece_plan_val
    row["nll_cal"] = nll_plan_val if is_cv_mode else float("nan")
    row["ece_cal"] = ece_plan_val if is_cv_mode else float("nan")
    row["nll_recon_unobs"] = nll_unobs_val
    row["t_plan"] = float(t_plan)
    row["t_oracle"] = float(t_oracle)
    row["t_cv"] = float(t_cv) if is_cv_mode else float("nan")
    row["recal_skipped"] = int(recal_skipped)
    row["rho_ent_err"] = _compute_rho_ent_err(
        belief_plan=belief_plan,
        world=world,
        unobs_mask=unobs_mask,
        rng=rho_rng,
        max_cells=rho_max_cells,
    )

    if hasattr(model, "predict_vacuity") and state.n_observed > 0:
        obs_r, obs_c = np.nonzero(state.observed_mask)
        vac = np.asarray(model.predict_vacuity(world.features[obs_r, obs_c]), dtype=np.float64)
        row["edl_vacuity_obs"] = float(np.mean(vac))
        row["edl_bald_obs"] = float(np.mean(belief_recon.mutual_info[obs_r, obs_c]))
    else:
        row["edl_vacuity_obs"] = float("nan")
        row["edl_bald_obs"] = float("nan")

    return row


def _fit_and_build_beliefs(
    model: ProbClassifier,
    world: World,
    state: VehicleState,
    first_obs_dist: np.ndarray,
    *,
    n_samples: int,
    batch_size: int,
    plan_temperature: float | str,
    t_grid: np.ndarray,
    current_t_cv: float,
    next_recal_m: float,
    recal_every_m: float,
    recal_seg_m: float,
    recal_n_folds: int,
    recal_min_fold_obs: int,
    model_factory: Callable[[], ProbClassifier] | None,
) -> tuple[Belief, Belief, float, float, float, int, float]:
    """Fit model once, draw grid samples once, compute recon/plan beliefs and temperatures."""
    obs_rows, obs_cols = np.nonzero(state.observed_mask)
    x_obs = world.features[obs_rows, obs_cols]
    y_obs = state.observed_labels[obs_rows, obs_cols]
    model.fit(x_obs, y_obs)

    samples_valid, valid_rows, valid_cols = sample_grid_from_model(
        model=model,
        world=world,
        n_samples=n_samples,
        batch_size=batch_size,
    )
    belief_recon = build_belief_from_samples(
        samples_valid=samples_valid,
        valid_rows=valid_rows,
        valid_cols=valid_cols,
        world=world,
        temperature=1.0,
    )

    # Always compute oracle temperature T_or over all valid labeled cells (Spec 05b §4.2)
    if valid_rows.size > 0:
        y_valid = world.labels[valid_rows, valid_cols]
        labeled = y_valid != IGNORE_LABEL
        if np.any(labeled):
            t_oracle = search_temperature_grid(
                samples_valid[:, labeled, :],
                y_valid[labeled],
                t_grid=t_grid,
            )
        else:
            t_oracle = 1.0
    else:
        t_oracle = 1.0

    recal_skipped = 0
    if plan_temperature == "cv":
        if state.total_distance_m >= next_recal_m - BUDGET_EPS:
            while next_recal_m <= state.total_distance_m + BUDGET_EPS:
                next_recal_m += recal_every_m
            d_obs = first_obs_dist[obs_rows, obs_cols]
            new_t_cv, skipped = _run_cv_recalibration(
                model=model,
                x_obs=x_obs,
                y_obs=y_obs,
                d_obs=d_obs,
                n_classes=world.n_classes,
                n_samples=n_samples,
                batch_size=batch_size,
                t_grid=t_grid,
                seg_m=recal_seg_m,
                n_folds=recal_n_folds,
                min_fold_obs=recal_min_fold_obs,
                model_factory=model_factory,
            )
            if skipped or new_t_cv is None:
                recal_skipped = 1
            else:
                current_t_cv = float(new_t_cv)
        t_plan = float(current_t_cv)
    elif plan_temperature == "oracle":
        t_plan = float(t_oracle)
    else:
        t_plan = float(plan_temperature)

    if t_plan == 1.0:
        belief_plan = belief_recon
    else:
        belief_plan = build_belief_from_samples(
            samples_valid=samples_valid,
            valid_rows=valid_rows,
            valid_cols=valid_cols,
            world=world,
            temperature=t_plan,
        )

    return belief_recon, belief_plan, t_plan, t_oracle, current_t_cv, recal_skipped, next_recal_m


def _validate_plan_temperature(plan_temperature: float | str) -> float | str:
    """Validate ``plan_temperature`` argument (positive finite float, ``'cv'``, or ``'oracle'``)."""
    if isinstance(plan_temperature, str):
        low = plan_temperature.lower()
        if low in ("cv", "oracle"):
            return low
        raise ValueError(
            f"plan_temperature string must be 'cv' or 'oracle', got {plan_temperature!r}."
        )
    val = float(plan_temperature)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"plan_temperature must be finite and > 0, got {plan_temperature!r}.")
    return val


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
    plan_temperature: float | str = 1.0,
    recal_every_m: float = DEFAULT_RECAL_EVERY_M,
    recal_seg_m: float = DEFAULT_RECAL_SEG_M,
    recal_n_folds: int = DEFAULT_RECAL_N_FOLDS,
    recal_min_fold_obs: int = DEFAULT_RECAL_MIN_FOLD_OBS,
    t_grid: Sequence[float] | np.ndarray | None = None,
    model_factory: Callable[[], ProbClassifier] | None = None,
    rho_max_cells: int = DEFAULT_RHO_MAX_CELLS,
    belief_hook: (
        Callable[[ProbClassifier, World, Belief, int], dict[str, np.ndarray]] | None
    ) = None,
    drift_model: DriftModel | None = None,
    true_label_grid: PaddedLabelGrid | None = None,
) -> MissionResult:
    """Execute one complete IPP mission and optionally persist/resume outputs.

    Outputs saved under ``<output_dir>/<exp_name>/<strategy.name>_seed<seed>/``:
        - ``curve.csv``
        - ``trajectory.npz``
        - ``config.yaml`` (when ``config_snapshot`` is provided)

    If ``curve.csv`` already exists and ``overwrite`` is ``False``, the run is skipped
    and loaded from disk (resume support).

    # Spec 04, Sec. 5; Spec 05b, Sec. 2, 4, 5
    """
    if budget_m < 0.0:
        raise ValueError(f"budget_m must be >= 0, got {budget_m}.")
    if refit_every_m <= 0.0:
        raise ValueError(f"refit_every_m must be positive, got {refit_every_m}.")
    if recal_every_m <= 0.0:
        raise ValueError(f"recal_every_m must be positive, got {recal_every_m}.")
    plan_temp = _validate_plan_temperature(plan_temperature)
    is_cv_mode = plan_temp == "cv"
    t_grid_arr = DEFAULT_T_GRID if t_grid is None else np.asarray(t_grid, dtype=np.float64)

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
    first_obs_dist = np.full((world.height, world.width), np.nan, dtype=np.float64)
    init_obs_rng = make_rng(int(seed) + INIT_OBS_SEED_OFFSET)

    use_drift = drift_model is not None and not drift_model.is_zero
    drift_tracker = DriftTracker(true_waypoints=[]) if drift_model is not None else None

    def _move(target_xy: tuple[float, float], obs_rng: np.random.Generator) -> StepResult:
        if use_drift:
            assert drift_model is not None and drift_tracker is not None
            return step_vehicle_with_drift(
                state=state,
                target=target_xy,
                world=world,
                obs_radius_m=obs_radius_m,
                drift_model=drift_model,
                tracker=drift_tracker,
                obs_flip_prob=obs_flip_prob,
                rng=obs_rng,
                true_label_grid=true_label_grid,
            )
        return step_vehicle(
            state=state,
            target=target_xy,
            world=world,
            obs_radius_m=obs_radius_m,
            obs_flip_prob=obs_flip_prob,
            rng=obs_rng,
        )

    init_step = _move(init_end, init_obs_rng)
    _record_first_obs_dists(first_obs_dist, init_step, dist_before=0.0, world=world)

    # 2) Initial model fit & evaluation
    records: list[dict[str, float | int]] = []
    current_t_cv = 1.0
    next_recal_m = float(recal_every_m)
    n_refits = 0

    def _do_refit() -> Belief:
        nonlocal current_t_cv, next_recal_m, n_refits
        (
            belief_recon,
            belief_plan,
            t_plan_val,
            t_or_val,
            current_t_cv,
            recal_skip,
            next_recal_m,
        ) = _fit_and_build_beliefs(
            model=model,
            world=world,
            state=state,
            first_obs_dist=first_obs_dist,
            n_samples=n_samples,
            batch_size=batch_size,
            plan_temperature=plan_temp,
            t_grid=t_grid_arr,
            current_t_cv=current_t_cv,
            next_recal_m=next_recal_m,
            recal_every_m=recal_every_m,
            recal_seg_m=recal_seg_m,
            recal_n_folds=recal_n_folds,
            recal_min_fold_obs=recal_min_fold_obs,
            model_factory=model_factory,
        )
        n_refits += 1
        if belief_hook is not None:
            extra_maps = belief_hook(model, world, belief_plan, n_refits - 1)
            belief_plan = replace(belief_plan, extras=dict(extra_maps))
        rho_rng = make_rng(int(seed) + RHO_SEED_OFFSET + n_refits)
        row = _evaluate_beliefs(
            belief_recon=belief_recon,
            belief_plan=belief_plan,
            world=world,
            state=state,
            ece_bins=ece_bins,
            t_plan=t_plan_val,
            t_oracle=t_or_val,
            t_cv=current_t_cv,
            recal_skipped=recal_skip,
            is_cv_mode=is_cv_mode,
            rho_rng=rho_rng,
            rho_max_cells=rho_max_cells,
            model=model,
        )
        if drift_model is not None and drift_tracker is not None:
            row["drift_m"] = float(drift_model.magnitude_m)
            row["n_lost_true"] = int(drift_tracker.n_lost_true)
            row["n_lost_est"] = int(drift_tracker.n_lost_est)
            row["n_obs_events"] = int(drift_tracker.n_obs_events)
            row["frac_mislabeled"] = float(drift_tracker.frac_mislabeled)
        records.append(row)
        return belief_plan

    belief = _do_refit()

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
            dist_before = state.total_distance_m
            step = _move(target, mission_obs_rng)
            _record_first_obs_dists(first_obs_dist, step, dist_before=dist_before, world=world)
            steps_taken += 1
            if step.distance_m <= GEOM_EPS:
                break

            dist_since_refit += step.distance_m
            budget_done = state.remaining_budget_m <= BUDGET_EPS
            if dist_since_refit >= refit_every_m - BUDGET_EPS or budget_done:
                belief = _do_refit()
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
                    dist_before = state.total_distance_m
                    step = _move(sub_target, mission_obs_rng)
                    _record_first_obs_dists(
                        first_obs_dist, step, dist_before=dist_before, world=world
                    )
                    if step.distance_m > GEOM_EPS:
                        moved_any = True
                    belief = _do_refit()
                    next_exact_refit_m += refit_every_m
                else:
                    dist_before = state.total_distance_m
                    step = _move(target, mission_obs_rng)
                    _record_first_obs_dists(
                        first_obs_dist, step, dist_before=dist_before, world=world
                    )
                    if step.distance_m > GEOM_EPS:
                        moved_any = True
                    if state.remaining_budget_m <= BUDGET_EPS:
                        belief = _do_refit()
                    break
            steps_taken += 1
            if not moved_any:
                break

    elapsed_s = time.perf_counter() - t0
    curve_df = pd.DataFrame.from_records(records)
    waypoints_arr = np.asarray(state.waypoints, dtype=np.float64)
    true_waypoints_arr: np.ndarray | None = None
    if drift_model is not None:
        if use_drift and drift_tracker is not None:
            true_waypoints_arr = np.asarray(drift_tracker.true_waypoints, dtype=np.float64)
        else:
            true_waypoints_arr = waypoints_arr.copy()

    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        curve_df.to_csv(run_dir / "curve.csv", index=False)
        traj_payload: dict[str, Any] = {
            "waypoints": waypoints_arr,
            "observed_mask": state.observed_mask,
            "observed_labels": state.observed_labels,
            "n_refits": np.int64(n_refits),
            "elapsed_s": np.float64(elapsed_s),
            "total_distance_m": np.float64(state.total_distance_m),
        }
        if true_waypoints_arr is not None:
            traj_payload["true_waypoints"] = true_waypoints_arr
        np.savez_compressed(run_dir / "trajectory.npz", **traj_payload)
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
        true_waypoints=true_waypoints_arr,
    )
