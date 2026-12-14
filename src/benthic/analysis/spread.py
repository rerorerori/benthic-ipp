"""Spatial spread and path-revisit metrics for IPP trajectories (Spec 06, Sec. 6; AG-14).

Computes three descriptive metrics at each evaluation budget distance ``B`` from saved
``trajectory.npz`` files (``waypoints`` and ``observed_mask``):
    1. ``n_blocks_obs``: number of ``goal_block_m`` (200 m) grid blocks containing at
       least one observed cell (out of 25 on a 1 km x 1 km window).
    2. ``bbox_area_frac``: axis-aligned bounding-box area of observed cells divided by
       total window area ``(r_max - r_min + 1) * (c_max - c_min + 1) / (H * W)``.
    3. ``revisit_step_frac``: fraction of movement steps observing at least one cell
       already observed prior to the immediately preceding step (excluding the shared
       endpoint overlap between consecutive steps so non-crossing paths score 0).

Applies uniformly to M6, M5, and M5c trajectories.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benthic.ipp.vehicle import GEOM_EPS

DEFAULT_CELL_M: float = 5.0
DEFAULT_OBS_RADIUS_M: float = 2.5
DEFAULT_GOAL_BLOCK_M: float = 200.0
BUDGET_TOL_M: float = 1e-6


def _segment_cells_in_mask(
    start: tuple[float, float],
    end: tuple[float, float],
    valid_mask: np.ndarray,
    cell_m: float,
    obs_radius_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rows, cols)`` of ``valid_mask`` cells within ``obs_radius_m`` of ``[start, end]``.

    Matches :func:`benthic.ipp.vehicle.observed_cells_along_segment` geometry exactly.
    """
    h, w = valid_mask.shape
    x1, y1 = float(start[0]), float(start[1])
    x2, y2 = float(end[0]), float(end[1])

    c_min = max(0, int(np.floor((min(x1, x2) - obs_radius_m) / cell_m)) - 1)
    c_max = min(w - 1, int(np.ceil((max(x1, x2) + obs_radius_m) / cell_m)) + 1)
    r_min = max(0, int(np.floor((min(y1, y2) - obs_radius_m) / cell_m)) - 1)
    r_max = min(h - 1, int(np.ceil((max(y1, y2) + obs_radius_m) / cell_m)) + 1)
    if r_min > r_max or c_min > c_max:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    rows_1d = np.arange(r_min, r_max + 1, dtype=np.int64)
    cols_1d = np.arange(c_min, c_max + 1, dtype=np.int64)
    ys = (rows_1d.astype(np.float64) + 0.5) * cell_m
    xs = (cols_1d.astype(np.float64) + 0.5) * cell_m
    gx = xs[None, :]
    gy = ys[:, None]

    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= GEOM_EPS * GEOM_EPS:
        dist_sq = (gx - x1) ** 2 + (gy - y1) ** 2
    else:
        t = np.clip(((gx - x1) * dx + (gy - y1) * dy) / seg_len_sq, 0.0, 1.0)
        dist_sq = (gx - (x1 + t * dx)) ** 2 + (gy - (y1 + t * dy)) ** 2

    thresh_sq = (obs_radius_m + GEOM_EPS) ** 2
    sub_valid = valid_mask[r_min : r_max + 1, c_min : c_max + 1]
    hit = (dist_sq <= thresh_sq) & sub_valid
    rel_r, rel_c = np.nonzero(hit)
    return rel_r.astype(np.int64) + r_min, rel_c.astype(np.int64) + c_min


def _snapshot_metrics(
    obs_mask: np.ndarray,
    *,
    block_px: int,
    n_revisit_steps: int,
    n_steps: int,
) -> dict[str, float | int]:
    """Compute spread & revisit metrics from a cumulative observed mask."""
    h, w = obs_mask.shape
    rows, cols = np.nonzero(obs_mask)
    if rows.size == 0:
        return {
            "n_obs_cells": 0,
            "n_blocks_obs": 0,
            "n_blocks_total": int(np.ceil(h / block_px) * np.ceil(w / block_px)),
            "bbox_area_frac": 0.0,
            "revisit_step_frac": 0.0,
            "n_steps": int(n_steps),
        }

    bi = rows // block_px
    bj = cols // block_px
    n_cols_blocks = int(np.ceil(w / block_px))
    n_rows_blocks = int(np.ceil(h / block_px))
    block_ids = bi * n_cols_blocks + bj
    n_blocks_obs = int(np.unique(block_ids).size)

    r_min, r_max = int(rows.min()), int(rows.max())
    c_min, c_max = int(cols.min()), int(cols.max())
    bbox_frac = float((r_max - r_min + 1) * (c_max - c_min + 1)) / float(h * w)
    revisit_frac = float(n_revisit_steps) / float(n_steps) if n_steps > 0 else 0.0

    return {
        "n_obs_cells": int(rows.size),
        "n_blocks_obs": n_blocks_obs,
        "n_blocks_total": int(n_rows_blocks * n_cols_blocks),
        "bbox_area_frac": bbox_frac,
        "revisit_step_frac": revisit_frac,
        "n_steps": int(n_steps),
    }


def compute_trajectory_spread_metrics(
    waypoints: np.ndarray,
    observed_mask: np.ndarray,
    budgets_m: Sequence[float],
    *,
    cell_m: float = DEFAULT_CELL_M,
    obs_radius_m: float = DEFAULT_OBS_RADIUS_M,
    goal_block_m: float = DEFAULT_GOAL_BLOCK_M,
) -> dict[int, dict[str, float | int]]:
    """Replay ``waypoints`` up to each budget in ``budgets_m`` and compute spread/revisit metrics.

    Uses ``observed_mask`` (from ``trajectory.npz``) as the valid-cell filter so results
    respect exact raster validity without reloading GeoTIFF rasters.
    """
    wps = np.asarray(waypoints, dtype=np.float64)
    final_mask = np.asarray(observed_mask, dtype=bool)
    if final_mask.ndim != 2:
        raise ValueError(f"observed_mask must be 2D, got shape {final_mask.shape}.")

    block_px = max(1, int(round(goal_block_m / cell_m)))
    sorted_budgets = sorted(float(b) for b in budgets_m)
    out: dict[int, dict[str, float | int]] = {}
    if not sorted_budgets:
        return out

    h, w = final_mask.shape
    cur_mask = np.zeros((h, w), dtype=bool)
    obs_before_prev = np.zeros((h, w), dtype=bool)
    prev_r = np.empty(0, dtype=np.int64)
    prev_c = np.empty(0, dtype=np.int64)

    cum_dist = 0.0
    n_steps = 0
    n_revisit_steps = 0
    b_idx = 0

    if wps.ndim == 2 and len(wps) >= 2:
        for i in range(len(wps) - 1):
            if b_idx >= len(sorted_budgets):
                break
            x0, y0 = float(wps[i, 0]), float(wps[i, 1])
            x1, y1 = float(wps[i + 1, 0]), float(wps[i + 1, 1])
            seg_len = float(np.hypot(x1 - x0, y1 - y0))
            if seg_len <= GEOM_EPS:
                continue

            # Walk across any budget thresholds inside this segment
            seg_start = (x0, y0)
            rem_len = seg_len
            dx = (x1 - x0) / seg_len
            dy = (y1 - y0) / seg_len

            while rem_len > GEOM_EPS and b_idx < len(sorted_budgets):
                next_b = sorted_budgets[b_idx]
                dist_to_b = next_b - cum_dist
                if dist_to_b <= rem_len + BUDGET_TOL_M:
                    step_d = max(0.0, min(rem_len, dist_to_b))
                    seg_end = (seg_start[0] + step_d * dx, seg_start[1] + step_d * dy)
                    r, c = _segment_cells_in_mask(
                        seg_start, seg_end, final_mask, cell_m, obs_radius_m
                    )
                    if step_d > GEOM_EPS:
                        n_steps += 1
                        if r.size > 0 and np.any(obs_before_prev[r, c]):
                            n_revisit_steps += 1
                        if prev_r.size > 0:
                            obs_before_prev[prev_r, prev_c] = True
                        cur_mask[r, c] = True
                        prev_r, prev_c = r, c

                    cum_dist += step_d
                    rem_len -= step_d
                    seg_start = seg_end

                    out[int(round(next_b))] = _snapshot_metrics(
                        cur_mask,
                        block_px=block_px,
                        n_revisit_steps=n_revisit_steps,
                        n_steps=n_steps,
                    )
                    b_idx += 1
                else:
                    seg_end = (x1, y1)
                    r, c = _segment_cells_in_mask(
                        seg_start, seg_end, final_mask, cell_m, obs_radius_m
                    )
                    n_steps += 1
                    if r.size > 0 and np.any(obs_before_prev[r, c]):
                        n_revisit_steps += 1
                    if prev_r.size > 0:
                        obs_before_prev[prev_r, prev_c] = True
                    cur_mask[r, c] = True
                    prev_r, prev_c = r, c
                    cum_dist += rem_len
                    rem_len = 0.0

    # Fill any remaining budgets >= total trajectory length with final state
    while b_idx < len(sorted_budgets):
        b_int = int(round(sorted_budgets[b_idx]))
        out[b_int] = _snapshot_metrics(
            cur_mask,
            block_px=block_px,
            n_revisit_steps=n_revisit_steps,
            n_steps=n_steps,
        )
        b_idx += 1

    return out


def compute_spread_table(
    windows_df: pd.DataFrame,
    *,
    budgets_m: Sequence[float] = (4000.0, 5500.0, 8000.0),
    seeds: Sequence[int] = (0, 1, 2),
    m6_runs_dir: Path | None = None,
    m6_strategies: Sequence[str] = ("rollout_hybrid", "rollout_hybrid_d1", "rollout_hybrid_lab"),
    m5_runs_dir: Path | None = None,
    m5_strategies: Sequence[str] = (
        "thesis_hybrid",
        "lawnmower",
        "entropy_greedy",
        "bald_greedy",
    ),
    m5c_runs_dir: Path | None = None,
    m5c_strategies: Sequence[str] = ("ibv_greedy", "ibv_v2", "bv_greedy"),
    cell_m: float = DEFAULT_CELL_M,
    obs_radius_m: float = DEFAULT_OBS_RADIUS_M,
    goal_block_m: float = DEFAULT_GOAL_BLOCK_M,
) -> pd.DataFrame:
    """Compute unified spread & revisit table across M6, M5, and M5c eval runs (GP)."""
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    b_list = [int(round(b)) for b in budgets_m]
    b_max = max(b_list)
    rows: list[dict[str, Any]] = []

    def _process_traj(
        source: str,
        strategy: str,
        block: str,
        window_id: str,
        seed: int,
        traj_path: Path,
        eval_budgets: Sequence[int],
    ) -> None:
        if not traj_path.exists():
            return
        with np.load(traj_path) as data:
            wps = np.asarray(data["waypoints"], dtype=np.float64)
            obs_mask = np.asarray(data["observed_mask"], dtype=bool)
        metrics_by_b = compute_trajectory_spread_metrics(
            wps,
            obs_mask,
            eval_budgets,
            cell_m=cell_m,
            obs_radius_m=obs_radius_m,
            goal_block_m=goal_block_m,
        )
        for b_int, m in metrics_by_b.items():
            rows.append(
                {
                    "source": source,
                    "strategy": strategy,
                    "block": block,
                    "window_id": window_id,
                    "seed": int(seed),
                    "budget_m": int(b_int),
                    **m,
                }
            )

    for wrow in eval_wins.itertuples(index=False):
        blk = str(wrow.block)
        wid = str(wrow.window_id)
        for s in seeds:
            if m6_runs_dir is not None:
                for strat in m6_strategies:
                    tp = (
                        m6_runs_dir
                        / "gp"
                        / blk
                        / wid
                        / strat
                        / f"b{b_max}"
                        / f"s{s}"
                        / "trajectory.npz"
                    )
                    _process_traj("M6", strat, blk, wid, s, tp, b_list)

            if m5_runs_dir is not None:
                for strat in m5_strategies:
                    if strat == "lawnmower":
                        for b_int in b_list:
                            tp = (
                                m5_runs_dir
                                / "gp"
                                / blk
                                / wid
                                / f"lawnmower_B{b_int}_seed{s}"
                                / "trajectory.npz"
                            )
                            _process_traj("M5", strat, blk, wid, s, tp, [b_int])
                    else:
                        tp = m5_runs_dir / "gp" / blk / wid / f"{strat}_seed{s}" / "trajectory.npz"
                        _process_traj("M5", strat, blk, wid, s, tp, b_list)

            if m5c_runs_dir is not None:
                for strat in m5c_strategies:
                    tp = (
                        m5c_runs_dir
                        / "gp"
                        / blk
                        / wid
                        / strat
                        / f"b{b_max}"
                        / f"s{s}"
                        / "trajectory.npz"
                    )
                    _process_traj("M5c", strat, blk, wid, s, tp, b_list)

    return pd.DataFrame(rows)
