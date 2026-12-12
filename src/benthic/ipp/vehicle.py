"""AUV state, linear motion with budget truncation, and camera swath observation geometry.

Limitations (see docs/specs/04-ipp-sim.md Sec. 3 & 9):
    - Point-mass holonomic motion along piecewise-linear segments (no turning-radius
      or Dubins constraints, no ocean current drift).
    - In-situ label observation proxy: cells whose center lies within ``obs_radius_m``
      of the traversed segment reveal their ground-truth label (optionally corrupted
      with probability ``obs_flip_prob``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from benthic.ipp.world import IGNORE_LABEL, World

GEOM_EPS: float = 1e-12
BUDGET_EPS: float = 1e-9


@dataclass
class VehicleState:
    """Mutable or snapshot state of an AUV mission over a :class:`World`."""

    x: float
    y: float
    remaining_budget_m: float
    total_distance_m: float
    observed_mask: np.ndarray
    observed_labels: np.ndarray
    waypoints: list[tuple[float, float]]

    @property
    def position(self) -> tuple[float, float]:
        return (self.x, self.y)

    @property
    def n_observed(self) -> int:
        return int(np.sum(self.observed_mask))


@dataclass(frozen=True)
class StepResult:
    """Summary of a single linear segment traversed by the AUV."""

    start: tuple[float, float]
    end: tuple[float, float]
    distance_m: float
    truncated: bool
    new_rows: np.ndarray
    new_cols: np.ndarray


def make_initial_state(
    start: tuple[float, float],
    budget_m: float,
    world: World,
) -> VehicleState:
    """Create a fresh :class:`VehicleState` clipped to ``world`` bounds."""
    if budget_m < 0.0:
        raise ValueError(f"budget_m must be >= 0, got {budget_m}.")
    sx, sy = world.clip_point(start[0], start[1])
    observed_mask = np.zeros((world.height, world.width), dtype=bool)
    observed_labels = np.full((world.height, world.width), IGNORE_LABEL, dtype=np.int64)
    return VehicleState(
        x=sx,
        y=sy,
        remaining_budget_m=float(budget_m),
        total_distance_m=0.0,
        observed_mask=observed_mask,
        observed_labels=observed_labels,
        waypoints=[(sx, sy)],
    )


def observed_cells_along_segment(
    start: tuple[float, float],
    end: tuple[float, float],
    world: World,
    obs_radius_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rows, cols)`` of valid cells within ``obs_radius_m`` of segment ``[start, end]``.

    Distance is exact Euclidean distance from each raster cell center
    ``((c + 0.5) * cell_m, (r + 0.5) * cell_m)`` to the closed line segment
    ``[start, end]``. Cells with ``dist <= obs_radius_m + GEOM_EPS`` that satisfy
    ``world.valid[r, c]`` and ``world.labels[r, c] != IGNORE_LABEL`` are returned.

    # Spec 04, Sec. 3
    """
    if obs_radius_m < 0.0:
        raise ValueError(f"obs_radius_m must be >= 0, got {obs_radius_m}.")

    x1, y1 = float(start[0]), float(start[1])
    x2, y2 = float(end[0]), float(end[1])
    cell_m = world.cell_m

    # Tight bounding box around the segment padded by obs_radius_m + 1 cell safety margin
    c_min = max(0, int(np.floor((min(x1, x2) - obs_radius_m) / cell_m)) - 1)
    c_max = min(world.width - 1, int(np.ceil((max(x1, x2) + obs_radius_m) / cell_m)) + 1)
    r_min = max(0, int(np.floor((min(y1, y2) - obs_radius_m) / cell_m)) - 1)
    r_max = min(world.height - 1, int(np.ceil((max(y1, y2) + obs_radius_m) / cell_m)) + 1)

    if r_min > r_max or c_min > c_max:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    rows_1d = np.arange(r_min, r_max + 1, dtype=np.int64)
    cols_1d = np.arange(c_min, c_max + 1, dtype=np.int64)
    ys = (rows_1d.astype(np.float64) + 0.5) * cell_m
    xs = (cols_1d.astype(np.float64) + 0.5) * cell_m

    # Broadcast over sub-grid (R_sub, C_sub)
    gx = xs[None, :]
    gy = ys[:, None]

    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy

    if seg_len_sq <= GEOM_EPS * GEOM_EPS:
        dist_sq = (gx - x1) ** 2 + (gy - y1) ** 2
    else:
        t = ((gx - x1) * dx + (gy - y1) * dy) / seg_len_sq
        t = np.clip(t, 0.0, 1.0)
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        dist_sq = (gx - proj_x) ** 2 + (gy - proj_y) ** 2

    thresh_sq = (obs_radius_m + GEOM_EPS) ** 2
    sub_valid = world.valid[r_min : r_max + 1, c_min : c_max + 1]
    hit = (dist_sq <= thresh_sq) & sub_valid
    rel_r, rel_c = np.nonzero(hit)
    return rel_r.astype(np.int64) + r_min, rel_c.astype(np.int64) + c_min


def step_vehicle(
    state: VehicleState,
    target: tuple[float, float],
    world: World,
    obs_radius_m: float,
    obs_flip_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> StepResult:
    """Advance ``state`` linearly toward ``target`` within world bounds and remaining budget.

    Modifies ``state`` in place (updating position, budget, waypoints, and observed cells)
    and returns a :class:`StepResult`. If the segment exceeds ``remaining_budget_m``, it
    is truncated cleanly so ``total_distance_m <= initial_budget_m`` (within ``BUDGET_EPS``).
    """
    if not (0.0 <= obs_flip_prob <= 1.0):
        raise ValueError(f"obs_flip_prob must be in [0, 1], got {obs_flip_prob}.")
    if obs_flip_prob > 0.0 and rng is None:
        raise ValueError("rng must be provided when obs_flip_prob > 0.")

    start = (state.x, state.y)
    tx, ty = world.clip_point(target[0], target[1])

    dx = tx - start[0]
    dy = ty - start[1]
    dist = float(np.hypot(dx, dy))

    truncated = False
    if state.remaining_budget_m <= 0.0 or dist <= GEOM_EPS:
        end = start
        actual_dist = 0.0
    elif dist > state.remaining_budget_m:
        ratio = state.remaining_budget_m / dist
        ex, ey = world.clip_point(start[0] + ratio * dx, start[1] + ratio * dy)
        end = (ex, ey)
        actual_dist = state.remaining_budget_m
        state.remaining_budget_m = 0.0
        truncated = True
    else:
        end = (tx, ty)
        actual_dist = dist
        state.remaining_budget_m = max(0.0, state.remaining_budget_m - actual_dist)

    state.x, state.y = end
    state.total_distance_m += actual_dist
    if actual_dist > 0.0:
        state.waypoints.append(end)

    rows, cols = observed_cells_along_segment(start, end, world, obs_radius_m)
    is_new = ~state.observed_mask[rows, cols]
    new_rows = rows[is_new]
    new_cols = cols[is_new]

    if new_rows.size > 0:
        true_labels = world.labels[new_rows, new_cols].astype(np.int64, copy=True)
        if obs_flip_prob > 0.0 and rng is not None:
            flips = rng.random(new_rows.size) < obs_flip_prob
            n_flips = int(np.sum(flips))
            if n_flips > 0:
                # Sample uniformly from the K - 1 other classes
                offsets = rng.integers(1, world.n_classes, size=n_flips)
                true_labels[flips] = (true_labels[flips] + offsets) % world.n_classes
        state.observed_mask[new_rows, new_cols] = True
        state.observed_labels[new_rows, new_cols] = true_labels

    return StepResult(
        start=start,
        end=end,
        distance_m=actual_dist,
        truncated=truncated,
        new_rows=new_rows,
        new_cols=new_cols,
    )
