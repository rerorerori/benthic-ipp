"""Synthetic navigation drift model and two-frame vehicle stepping (M9).

Implements:
    - :class:`DriftModel`: random-walk-heading cumulative position error
      ``e(s) = integral_0^s kappa * [cos theta(s'), sin theta(s')] ds'`` with
      ``Delta theta ~ N(0, sigma_theta^2 * Delta s)`` and dedicated RNG ``seed + 20_000``.
    - :class:`DriftTracker`: cumulative loss and mislabeling counters plus true-frame
      waypoints.
    - :func:`step_vehicle_with_drift`: two-frame movement and sensing (estimated frame
      for planner/budget/mask/features; true frame ``p = p_hat - e`` for labels).

# docs/specs/09-nav-drift.md, Sec. 2 & Sec. 3; AG-17
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from benthic.common.seed import make_rng
from benthic.ipp.vehicle import GEOM_EPS, StepResult, VehicleState
from benthic.ipp.world import DISK_LABEL_NODATA, IGNORE_LABEL, World

DRIFT_SEED_OFFSET: int = 20_000
DEFAULT_SIGMA_THETA_DEG_PER_SQRT_KM: float = 10.0
DEFAULT_TRUE_LABEL_PAD_PX: int = 20  # 100 m at 5 m/cell (covers |e| <= 40 m with margin)


@dataclass(frozen=True)
class PaddedLabelGrid:
    """Block-level reference label grid padded around a mission window (Spec 09 SAPMA-1).

    Allows reading true-frame labels when drift pushes ``p_true`` slightly outside the
    ``(H, W)`` mission window while staying inside the parent raster block.
    Window-relative index ``(r, c)`` maps to ``(r + pad_top, c + pad_left)``.
    """

    labels: np.ndarray  # shape (H + pad_top + pad_bottom, W + pad_left + pad_right), int64
    valid: np.ndarray  # same shape, bool (True where inside block & labeled)
    pad_top: int
    pad_left: int

    @classmethod
    def from_block_raster(
        cls,
        block_dir: str | Path,
        window: tuple[int, int, int, int],
        *,
        pad_px: int = DEFAULT_TRUE_LABEL_PAD_PX,
    ) -> PaddedLabelGrid:
        """Load padded reference labels from ``<block_dir>/label.tif`` around ``window``."""
        row0, col0, h, w = (int(v) for v in window)
        pad = max(0, int(pad_px))
        ph = h + 2 * pad
        pw = w + 2 * pad
        out_labels = np.full((ph, pw), IGNORE_LABEL, dtype=np.int64)
        out_valid = np.zeros((ph, pw), dtype=bool)

        bdir = Path(block_dir)
        with rasterio.open(bdir / "label.tif") as ds:
            r_start = max(0, row0 - pad)
            r_end = min(ds.height, row0 + h + pad)
            c_start = max(0, col0 - pad)
            c_end = min(ds.width, col0 + w + pad)
            if r_end > r_start and c_end > c_start:
                raw = ds.read(1, window=Window(c_start, r_start, c_end - c_start, r_end - r_start))
                dr0 = r_start - (row0 - pad)
                dc0 = c_start - (col0 - pad)
                dr1 = dr0 + (r_end - r_start)
                dc1 = dc0 + (c_end - c_start)
                lbl = np.where(raw == DISK_LABEL_NODATA, IGNORE_LABEL, raw.astype(np.int64))
                out_labels[dr0:dr1, dc0:dc1] = lbl
                out_valid[dr0:dr1, dc0:dc1] = lbl != IGNORE_LABEL

        return cls(labels=out_labels, valid=out_valid, pad_top=pad, pad_left=pad)


class DriftModel:
    """Cumulative dead-reckoning navigation drift model (Spec 09 §2).

    - ``e(0) = (0, 0)`` (or optional ``initial_error`` for deterministic unit tests).
    - ``theta(0) ~ U[0, 2*pi)`` drawn from dedicated RNG ``seed + 20_000``.
    - On each step of length ``delta_s_m``:
      ``Delta theta ~ N(0, sigma_theta^2 * delta_s_m)`` and
      ``e += kappa * delta_s_m * [cos theta, sin theta]``.
    - When ``kappa == 0`` (and ``initial_error == (0, 0)``), never draws from RNG
      and ``e`` remains identically ``(0, 0)`` (T9.1, T9.5).
    """

    def __init__(
        self,
        kappa: float,
        sigma_theta_deg_per_sqrt_km: float = DEFAULT_SIGMA_THETA_DEG_PER_SQRT_KM,
        seed: int = 0,
        *,
        initial_error: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        if kappa < 0.0:
            raise ValueError(f"kappa must be >= 0, got {kappa}.")
        if sigma_theta_deg_per_sqrt_km < 0.0:
            raise ValueError(
                f"sigma_theta_deg_per_sqrt_km must be >= 0, got {sigma_theta_deg_per_sqrt_km}."
            )
        self.kappa: float = float(kappa)
        self.sigma_theta_deg_per_sqrt_km: float = float(sigma_theta_deg_per_sqrt_km)
        self._sigma_rad_per_sqrt_m: float = math.radians(
            self.sigma_theta_deg_per_sqrt_km
        ) / math.sqrt(1000.0)
        self.seed: int = int(seed)
        self.ex: float = float(initial_error[0])
        self.ey: float = float(initial_error[1])

        if self.kappa == 0.0:
            self._rng: np.random.Generator | None = None
            self._theta: float = 0.0
        else:
            self._rng = make_rng(self.seed + DRIFT_SEED_OFFSET)
            self._theta = float(self._rng.uniform(0.0, 2.0 * math.pi))

    @property
    def error(self) -> tuple[float, float]:
        """Current cumulative position error ``(ex, ey)`` in meters."""
        return (self.ex, self.ey)

    @property
    def magnitude_m(self) -> float:
        """Euclidean drift magnitude ``|e|`` in meters."""
        return float(math.hypot(self.ex, self.ey))

    @property
    def is_zero(self) -> bool:
        """True iff ``kappa == 0`` and current error is identically zero (no-op fast path)."""
        return self.kappa == 0.0 and self.ex == 0.0 and self.ey == 0.0

    def step(self, delta_s_m: float) -> tuple[float, float]:
        """Advance drift error by movement distance ``delta_s_m`` and return new ``(ex, ey)``."""
        if self.kappa == 0.0 or delta_s_m <= 0.0:
            return (self.ex, self.ey)
        assert self._rng is not None
        if self._sigma_rad_per_sqrt_m > 0.0:
            d_theta = float(
                self._rng.normal(0.0, self._sigma_rad_per_sqrt_m * math.sqrt(delta_s_m))
            )
            self._theta += d_theta
        self.ex += self.kappa * delta_s_m * math.cos(self._theta)
        self.ey += self.kappa * delta_s_m * math.sin(self._theta)
        return (self.ex, self.ey)


@dataclass
class DriftTracker:
    """Cumulative observation loss, mislabeling counters, and true-frame waypoints."""

    true_waypoints: list[tuple[float, float]] = field(default_factory=list)
    n_lost_true: int = 0
    n_lost_est: int = 0
    n_obs_events: int = 0
    n_mislabeled: int = 0

    @property
    def frac_mislabeled(self) -> float:
        """Cumulative fraction of valid observations whose true label != estimated-cell label."""
        if self.n_obs_events == 0:
            return 0.0
        return float(self.n_mislabeled) / float(self.n_obs_events)

    @property
    def total_attempted(self) -> int:
        return self.n_obs_events + self.n_lost_true + self.n_lost_est

    @property
    def loss_rate(self) -> float:
        att = self.total_attempted
        if att == 0:
            return 0.0
        return float(self.n_lost_true + self.n_lost_est) / float(att)


def _all_grid_cells_along_segment(
    start: tuple[float, float],
    end: tuple[float, float],
    cell_m: float,
    obs_radius_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(rows, cols, t_proj)`` for all grid cells within ``obs_radius_m`` of segment.

    Includes cells outside ``[0, H) x [0, W)`` so out-of-window true-frame observations
    are counted accurately in ``n_lost_true`` (Spec 09 §3).
    """
    x1, y1 = float(start[0]), float(start[1])
    x2, y2 = float(end[0]), float(end[1])

    c_min = int(math.floor((min(x1, x2) - obs_radius_m) / cell_m)) - 1
    c_max = int(math.ceil((max(x1, x2) + obs_radius_m) / cell_m)) + 1
    r_min = int(math.floor((min(y1, y2) - obs_radius_m) / cell_m)) - 1
    r_max = int(math.ceil((max(y1, y2) + obs_radius_m) / cell_m)) + 1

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
        t_grid = np.zeros_like(gx + gy)
        dist_sq = (gx - x1) ** 2 + (gy - y1) ** 2
    else:
        t_grid = np.clip(((gx - x1) * dx + (gy - y1) * dy) / seg_len_sq, 0.0, 1.0)
        dist_sq = (gx - (x1 + t_grid * dx)) ** 2 + (gy - (y1 + t_grid * dy)) ** 2

    thresh_sq = (obs_radius_m + GEOM_EPS) ** 2
    hit = dist_sq <= thresh_sq
    rel_r, rel_c = np.nonzero(hit)
    if rel_r.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_i, empty_f
    return (
        rel_r.astype(np.int64) + r_min,
        rel_c.astype(np.int64) + c_min,
        t_grid[rel_r, rel_c].astype(np.float64),
    )


def step_vehicle_with_drift(
    state: VehicleState,
    target: tuple[float, float],
    world: World,
    obs_radius_m: float,
    drift_model: DriftModel,
    tracker: DriftTracker,
    obs_flip_prob: float = 0.0,
    rng: np.random.Generator | None = None,
    true_label_grid: PaddedLabelGrid | None = None,
) -> StepResult:
    """Advance ``state`` in the estimated frame while sensing labels in the true frame.

    - Estimated position ``p_hat`` advances linearly toward ``target`` within world bounds
      and remaining budget (exact same motion/budget logic as :func:`step_vehicle`).
    - Drift error ``e`` updates at the end of the step; within the step, ``e(t)`` is
      linearly interpolated between ``e_start`` and ``e_end``.
    - True path segment is ``[p_hat_start - e_start, p_hat_end - e_end]``.
    - Each true cell ``(r, c)`` within ``obs_radius_m`` maps to estimated cell
      ``(r_hat, c_hat) = (r + round(ey(t) / cell_m), c + round(ex(t) / cell_m))``.
    - Valid true cell + valid estimated cell writes ``observed_labels[r_hat, c_hat] = labels[r, c]``
      (last observation wins on collision) and sets ``observed_mask[r_hat, c_hat] = True``.

    # docs/specs/09-nav-drift.md, Sec. 3; AG-17
    """
    start_est = (state.x, state.y)
    e_start = drift_model.error
    tx, ty = world.clip_point(target[0], target[1])

    dx = tx - start_est[0]
    dy = ty - start_est[1]
    dist = float(math.hypot(dx, dy))

    truncated = False
    if state.remaining_budget_m <= 0.0 or dist <= GEOM_EPS:
        end_est = start_est
        actual_dist = 0.0
    elif dist > state.remaining_budget_m:
        ratio = state.remaining_budget_m / dist
        ex_c, ey_c = world.clip_point(start_est[0] + ratio * dx, start_est[1] + ratio * dy)
        end_est = (ex_c, ey_c)
        actual_dist = state.remaining_budget_m
        state.remaining_budget_m = 0.0
        truncated = True
    else:
        end_est = (tx, ty)
        actual_dist = dist
        state.remaining_budget_m = max(0.0, state.remaining_budget_m - actual_dist)

    state.x, state.y = end_est
    state.total_distance_m += actual_dist
    if actual_dist > 0.0:
        state.waypoints.append(end_est)

    e_end = drift_model.step(actual_dist)
    start_true = (start_est[0] - e_start[0], start_est[1] - e_start[1])
    end_true = (end_est[0] - e_end[0], end_est[1] - e_end[1])
    if not tracker.true_waypoints:
        tracker.true_waypoints.append(start_true)
    if actual_dist > 0.0:
        tracker.true_waypoints.append(end_true)

    t_rows, t_cols, t_proj = _all_grid_cells_along_segment(
        start_true, end_true, world.cell_m, obs_radius_m
    )
    if t_rows.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return StepResult(
            start=start_est,
            end=end_est,
            distance_m=actual_dist,
            truncated=truncated,
            new_rows=empty,
            new_cols=empty,
        )

    # Order cells along travel direction so "last observation wins" is deterministic along path
    order = np.argsort(t_proj, kind="mergesort")
    t_rows = t_rows[order]
    t_cols = t_cols[order]
    t_proj = t_proj[order]

    h, w = world.height, world.width
    in_true_bounds = (t_rows >= 0) & (t_rows < h) & (t_cols >= 0) & (t_cols < w)
    true_ok = np.zeros(t_rows.size, dtype=bool)
    true_lbl_all = np.full(t_rows.size, IGNORE_LABEL, dtype=np.int64)
    if np.any(in_true_bounds):
        ib_r = t_rows[in_true_bounds]
        ib_c = t_cols[in_true_bounds]
        true_ok[in_true_bounds] = world.valid[ib_r, ib_c] & (
            world.labels[ib_r, ib_c] != IGNORE_LABEL
        )
        true_lbl_all[in_true_bounds] = world.labels[ib_r, ib_c]

    # Spec 09 SAPMA-1: if true cell is outside window, read from block padded label raster
    out_of_win = ~in_true_bounds
    if true_label_grid is not None and np.any(out_of_win):
        pr = t_rows[out_of_win] + true_label_grid.pad_top
        pc = t_cols[out_of_win] + true_label_grid.pad_left
        ph, pw = true_label_grid.labels.shape
        in_pad = (pr >= 0) & (pr < ph) & (pc >= 0) & (pc < pw)
        if np.any(in_pad):
            out_idx = np.flatnonzero(out_of_win)[in_pad]
            pr_ok = pr[in_pad]
            pc_ok = pc[in_pad]
            pad_ok = true_label_grid.valid[pr_ok, pc_ok] & (
                true_label_grid.labels[pr_ok, pc_ok] != IGNORE_LABEL
            )
            true_ok[out_idx] = pad_ok
            true_lbl_all[out_idx] = true_label_grid.labels[pr_ok, pc_ok]

    n_lost_t = int(np.sum(~true_ok))
    tracker.n_lost_true += n_lost_t

    valid_idx = np.flatnonzero(true_ok)
    if valid_idx.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return StepResult(
            start=start_est,
            end=end_est,
            distance_m=actual_dist,
            truncated=truncated,
            new_rows=empty,
            new_cols=empty,
        )

    vr = t_rows[valid_idx]
    vc = t_cols[valid_idx]
    vp = t_proj[valid_idx]
    v_lbl = true_lbl_all[valid_idx]

    ex_t = e_start[0] + vp * (e_end[0] - e_start[0])
    ey_t = e_start[1] + vp * (e_end[1] - e_start[1])
    est_c = vc + np.rint(ex_t / world.cell_m).astype(np.int64)
    est_r = vr + np.rint(ey_t / world.cell_m).astype(np.int64)

    in_est_bounds = (est_r >= 0) & (est_r < h) & (est_c >= 0) & (est_c < w)
    est_ok = np.zeros(vr.size, dtype=bool)
    if np.any(in_est_bounds):
        eb_r = est_r[in_est_bounds]
        eb_c = est_c[in_est_bounds]
        est_ok[in_est_bounds] = world.valid[eb_r, eb_c]

    n_lost_e = int(np.sum(~est_ok))
    tracker.n_lost_est += n_lost_e

    ok_idx = np.flatnonzero(est_ok)
    if ok_idx.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return StepResult(
            start=start_est,
            end=end_est,
            distance_m=actual_dist,
            truncated=truncated,
            new_rows=empty,
            new_cols=empty,
        )

    er_ok = est_r[ok_idx]
    ec_ok = est_c[ok_idx]

    true_labels = v_lbl[ok_idx].astype(np.int64, copy=True)
    if obs_flip_prob > 0.0 and rng is not None:
        flips = rng.random(true_labels.size) < obs_flip_prob
        n_flips = int(np.sum(flips))
        if n_flips > 0:
            offsets = rng.integers(1, world.n_classes, size=n_flips)
            true_labels[flips] = (true_labels[flips] + offsets) % world.n_classes

    # Count mislabeling against estimated-cell reference labels
    est_ref_labels = world.labels[er_ok, ec_ok]
    tracker.n_obs_events += int(true_labels.size)
    tracker.n_mislabeled += int(np.sum(est_ref_labels != true_labels))

    # Track newly observed estimated cells for first_obs_dist, and write last-observation-wins
    new_r_list: list[int] = []
    new_c_list: list[int] = []
    for r_hat, c_hat, y_val in zip(er_ok, ec_ok, true_labels, strict=True):
        rh_i = int(r_hat)
        ch_i = int(c_hat)
        if not state.observed_mask[rh_i, ch_i]:
            state.observed_mask[rh_i, ch_i] = True
            new_r_list.append(rh_i)
            new_c_list.append(ch_i)
        state.observed_labels[rh_i, ch_i] = int(y_val)

    return StepResult(
        start=start_est,
        end=end_est,
        distance_m=actual_dist,
        truncated=truncated,
        new_rows=np.asarray(new_r_list, dtype=np.int64),
        new_cols=np.asarray(new_c_list, dtype=np.int64),
    )
