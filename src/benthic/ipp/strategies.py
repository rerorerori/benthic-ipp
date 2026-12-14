"""Informative path planning (IPP) strategies and belief representation.

All five strategies share the exact same interface:
    ``next_waypoint(state, world, belief) -> (x, y)``

None of the strategies inspect ``world.labels``; adaptive strategies rely strictly on
``belief`` (posterior predictive entropy and BALD mutual information computed with M0
metrics) and ``state.observed_mask``.

References:
    - Houlsby et al. (2011), "Bayesian Active Learning for Classification and
      Preference Learning" (BALD mutual information).
    - Shields, Pizarro & Williams (2020), "Towards Adaptive Benthic Habitat
      Mapping", ICRA 2020, Sec. III-B.
    - Docs/specs/04-ipp-sim.md, Sec. 4 (lawnmower, random, entropy_greedy,
      bald_greedy, thesis_hybrid).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from benthic.common.seed import make_rng
from benthic.ipp.vehicle import GEOM_EPS, VehicleState, observed_cells_along_segment
from benthic.ipp.world import World
from benthic.models.base import ProbClassifier
from benthic.models.calibration import apply_temperature_to_samples
from benthic.models.metrics import mutual_information, predictive_entropy

TIE_ATOL: float = 1e-12
MIN_CANDIDATE_DIST_M: float = 1e-9
DEFAULT_THESIS_PROGRESS_WEIGHT: float = 0.85
DEFAULT_THESIS_ENTROPY_WEIGHT: float = 0.15


@dataclass(frozen=True)
class Belief:
    """Current model belief over all cells in a :class:`World`.

    Attributes:
        probs: Predictive mean class probabilities, shape ``(H, W, K)``.
        entropy: Predictive Shannon entropy ``H[p_bar]`` in nats, shape ``(H, W)``.
        mutual_info: Epistemic BALD mutual information ``H[p_bar] - E_s H[p_s]``
            in nats, shape ``(H, W)``.
    """

    probs: np.ndarray
    entropy: np.ndarray
    mutual_info: np.ndarray
    extras: dict[str, np.ndarray] | None = None


def sample_grid_from_model(
    model: ProbClassifier,
    world: World,
    n_samples: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw full-grid valid-cell posterior probability samples once in batches.

    Preserves the exact batch loop order of :func:`build_belief_from_model` so
    models that reseed per ``predict_proba_samples`` call yield bit-identical draws.

    # docs/specs/05b-calibration.md, Sec. 2

    Returns:
        Tuple ``(samples_valid, valid_rows, valid_cols)`` with ``samples_valid``
        of shape ``(n_samples, N_valid, K)`` and dtype ``float64``.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    valid_rows, valid_cols = np.nonzero(world.valid)
    n_valid = valid_rows.size
    samples_all = np.empty((n_samples, n_valid, world.n_classes), dtype=np.float64)
    if n_valid == 0:
        return samples_all, valid_rows, valid_cols

    x_valid = world.features[valid_rows, valid_cols]
    for start in range(0, n_valid, batch_size):
        end = min(start + batch_size, n_valid)
        x_batch = x_valid[start:end]
        samples_all[:, start:end, :] = np.asarray(
            model.predict_proba_samples(x_batch, n_samples=n_samples),
            dtype=np.float64,
        )

    return samples_all, valid_rows, valid_cols


def build_belief_from_samples(
    samples_valid: np.ndarray,
    valid_rows: np.ndarray,
    valid_cols: np.ndarray,
    world: World,
    *,
    temperature: float = 1.0,
) -> Belief:
    """Construct a full-grid :class:`Belief` from valid-cell samples with optional temperature.

    When ``temperature == 1.0``, samples are untouched (bit-exact identity with M4/M5).

    # docs/specs/05b-calibration.md, Sec. 2 & 2.1
    """
    h, w, k = world.height, world.width, world.n_classes
    probs = np.full((h, w, k), 1.0 / k, dtype=np.float64)
    entropy = np.zeros((h, w), dtype=np.float64)
    mi = np.zeros((h, w), dtype=np.float64)

    if valid_rows.size == 0:
        return Belief(probs=probs, entropy=entropy, mutual_info=mi)

    scaled = apply_temperature_to_samples(samples_valid, temperature)
    mean_p = np.mean(scaled, axis=0)
    ent_v = predictive_entropy(mean_p)
    mi_v = mutual_information(scaled)

    probs[valid_rows, valid_cols] = mean_p
    entropy[valid_rows, valid_cols] = ent_v
    mi[valid_rows, valid_cols] = mi_v
    return Belief(probs=probs, entropy=entropy, mutual_info=mi)


def build_belief_from_model(
    model: ProbClassifier,
    world: World,
    n_samples: int,
    batch_size: int,
    *,
    temperature: float = 1.0,
) -> Belief:
    """Compute a full-grid :class:`Belief` in batches to bound memory usage.

    Only valid cells are evaluated through ``model.predict_proba_samples``.
    Uses M0 :func:`predictive_entropy` and :func:`mutual_information`.
    """
    samples_valid, valid_rows, valid_cols = sample_grid_from_model(
        model=model,
        world=world,
        n_samples=n_samples,
        batch_size=batch_size,
    )
    return build_belief_from_samples(
        samples_valid=samples_valid,
        valid_rows=valid_rows,
        valid_cols=valid_cols,
        world=world,
        temperature=temperature,
    )


def build_belief_from_probs(
    probs: np.ndarray,
    valid: np.ndarray,
    probs_samples: np.ndarray | None = None,
) -> Belief:
    """Build a :class:`Belief` directly from probability arrays (e.g. unit tests).

    Computes ``entropy`` via M0 :func:`predictive_entropy` and ``mutual_info`` via
    M0 :func:`mutual_information` (zero when ``probs_samples`` is omitted).
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 3:
        raise ValueError(f"probs must have shape (H, W, K), got {p.shape}.")
    h, w, _ = p.shape
    mask = np.asarray(valid, dtype=bool)
    if mask.shape != (h, w):
        raise ValueError(f"valid mask shape {mask.shape} does not match {(h, w)}.")

    entropy = np.zeros((h, w), dtype=np.float64)
    mi = np.zeros((h, w), dtype=np.float64)
    valid_rows, valid_cols = np.nonzero(mask)
    if valid_rows.size > 0:
        entropy[valid_rows, valid_cols] = predictive_entropy(p[valid_rows, valid_cols])
        if probs_samples is not None:
            ps = np.asarray(probs_samples, dtype=np.float64)
            if ps.ndim != 4 or ps.shape[1:] != p.shape:
                raise ValueError(f"probs_samples must have shape (S, H, W, K), got {ps.shape}.")
            mi[valid_rows, valid_cols] = mutual_information(ps[:, valid_rows, valid_cols, :])

    return Belief(probs=p.copy(), entropy=entropy, mutual_info=mi)


def generate_candidates(
    state: VehicleState,
    world: World,
    step_m: float,
    n_candidates: int,
) -> list[tuple[float, float]]:
    """Generate ``n_candidates`` equally spaced points at radius ``step_m`` clipped to world.

    Degenerate candidates that collapse onto the current position after clipping are
    removed. If all collapse (impossible on any non-degenerate world), falls back to
    the world center.
    """
    if step_m <= 0.0:
        raise ValueError(f"step_m must be positive, got {step_m}.")
    if n_candidates < 1:
        raise ValueError(f"n_candidates must be >= 1, got {n_candidates}.")

    angles = np.linspace(0.0, 2.0 * np.pi, n_candidates, endpoint=False)
    candidates: list[tuple[float, float]] = []
    for angle in angles:
        cx, cy = world.clip_point(
            state.x + step_m * float(np.cos(angle)),
            state.y + step_m * float(np.sin(angle)),
        )
        if float(np.hypot(cx - state.x, cy - state.y)) > MIN_CANDIDATE_DIST_M:
            candidates.append((cx, cy))

    if not candidates:
        candidates.append((0.5 * world.width_m, 0.5 * world.height_m))
    return candidates


def segment_utility(
    start: tuple[float, float],
    end: tuple[float, float],
    world: World,
    observed_mask: np.ndarray,
    utility_map: np.ndarray,
    obs_radius_m: float,
) -> float:
    """Compute utility per meter along ``[start, end]`` over unobserved valid cells.

    Utility = ``sum(utility_map[unobserved valid cells along segment]) / segment_length``.

    # Spec 04, Sec. 4
    """
    length = float(np.hypot(end[0] - start[0], end[1] - start[1]))
    if length <= MIN_CANDIDATE_DIST_M:
        return 0.0
    rows, cols = observed_cells_along_segment(start, end, world, obs_radius_m)
    if rows.size == 0:
        return 0.0
    unobs = ~observed_mask[rows, cols]
    if not np.any(unobs):
        return 0.0
    return float(np.sum(utility_map[rows[unobs], cols[unobs]])) / length


class Strategy(Protocol):
    """Unified waypoint planning interface for all M4 IPP strategies."""

    name: str

    def next_waypoint(
        self,
        state: VehicleState,
        world: World,
        belief: Belief | None,
    ) -> tuple[float, float]:
        """Select the next waypoint ``(x, y)`` in meters inside ``world``."""
        ...


def _build_lawnmower_vertices(
    start: tuple[float, float],
    world: World,
    lane_spacing_m: float,
    obs_radius_m: float,
) -> list[tuple[float, float]]:
    """Construct a boustrophedon sweep starting at the corner nearest to ``start``.

    Horizontal tracks run across ``[x_margin, W_m - x_margin]`` with vertical lane
    spacing ``lane_spacing_m`` starting from the nearest corner's ``y`` margin.
    """
    if lane_spacing_m <= 0.0:
        raise ValueError(f"lane_spacing_m must be positive, got {lane_spacing_m}.")

    margin = min(obs_radius_m, 0.5 * lane_spacing_m, 0.5 * world.width_m, 0.5 * world.height_m)
    x_left = margin
    x_right = max(x_left, world.width_m - margin)
    y_top = margin
    y_bottom = max(y_top, world.height_m - margin)

    # Pick corner closest to start
    corners = [
        (x_left, y_top, True, True),
        (x_right, y_top, False, True),
        (x_left, y_bottom, True, False),
        (x_right, y_bottom, False, False),
    ]
    _, _, start_left, start_top = min(
        corners,
        key=lambda c: float(np.hypot(c[0] - start[0], c[1] - start[1])),
    )

    # Generate lane y coordinates spaced by exact lane_spacing_m
    y_lanes: list[float] = []
    if start_top:
        curr_y = y_top
        while curr_y < y_bottom - GEOM_EPS:
            y_lanes.append(curr_y)
            curr_y += lane_spacing_m
        if not y_lanes or abs(y_lanes[-1] - y_bottom) > GEOM_EPS:
            y_lanes.append(y_bottom)
    else:
        curr_y = y_bottom
        while curr_y > y_top + GEOM_EPS:
            y_lanes.append(curr_y)
            curr_y -= lane_spacing_m
        if not y_lanes or abs(y_lanes[-1] - y_top) > GEOM_EPS:
            y_lanes.append(y_top)

    vertices: list[tuple[float, float]] = []
    going_right = start_left
    for y_val in y_lanes:
        if going_right:
            vertices.append((x_left, y_val))
            vertices.append((x_right, y_val))
        else:
            vertices.append((x_right, y_val))
            vertices.append((x_left, y_val))
        going_right = not going_right

    return vertices


def _lawnmower_path_length(
    start_xy: tuple[float, float],
    world: World,
    lane_spacing_m: float,
    obs_radius_m: float,
) -> float:
    """Compute exact Euclidean length from ``start_xy`` through the full lawnmower sweep."""
    verts = _build_lawnmower_vertices(
        start=start_xy,
        world=world,
        lane_spacing_m=lane_spacing_m,
        obs_radius_m=obs_radius_m,
    )
    pts = [start_xy, *verts]
    total = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:], strict=True):
        total += float(np.hypot(x1 - x0, y1 - y0))
    return total


def budget_matched_lane_spacing(
    world: World,
    start_xy: tuple[float, float],
    remaining_m: float,
    obs_radius_m: float = 2.5,
    tol_m: float = 1.0,
) -> float:
    """Return smallest lane spacing (binary search, ``tol_m``) fitting ``remaining_m``.

    # docs/specs/05-experiments.md §4 (budget-matched lawnmower)
    """
    if remaining_m <= 0.0:
        raise ValueError(f"remaining_m must be positive, got {remaining_m}.")
    if tol_m <= 0.0:
        raise ValueError(f"tol_m must be positive, got {tol_m}.")

    hi = float(world.height_m)
    min_possible_len = _lawnmower_path_length(start_xy, world, hi, obs_radius_m)
    if min_possible_len > remaining_m + GEOM_EPS:
        raise ValueError(
            f"Full 2-lane lawnmower sweep requires {min_possible_len:.2f} m, "
            f"which exceeds remaining_m={remaining_m:.2f} m."
        )

    lo = max(float(world.cell_m), 1.0)
    # If even the tightest spacing fits, return lo directly
    if _lawnmower_path_length(start_xy, world, lo, obs_radius_m) <= remaining_m + GEOM_EPS:
        return lo

    while (hi - lo) > tol_m:
        mid = 0.5 * (lo + hi)
        if _lawnmower_path_length(start_xy, world, mid, obs_radius_m) <= remaining_m + GEOM_EPS:
            hi = mid
        else:
            lo = mid
    return hi


class LawnmowerStrategy:
    """Boustrophedon (lawnmower) sweep starting from the nearest corner (no belief).

    Advances along the exact boustrophedon polyline in increments of ``step_m`` so that
    model refits and evaluation checkpoints occur at the same cadence as adaptive
    strategies without altering the geometric path.

    # Spec 04, Sec. 4 (Strategy 1)
    """

    name: str = "lawnmower"

    def __init__(
        self,
        lane_spacing_m: float,
        step_m: float,
        obs_radius_m: float,
    ) -> None:
        if lane_spacing_m <= 0.0:
            raise ValueError(f"lane_spacing_m must be positive, got {lane_spacing_m}.")
        if step_m <= 0.0:
            raise ValueError(f"step_m must be positive, got {step_m}.")
        self.lane_spacing_m = float(lane_spacing_m)
        self.step_m = float(step_m)
        self.obs_radius_m = float(obs_radius_m)
        self._vertices: list[tuple[float, float]] | None = None
        self._vertex_idx: int = 0

    @property
    def planned_vertices(self) -> list[tuple[float, float]]:
        """Return precomputed boustrophedon corner vertices (empty before first step)."""
        return [] if self._vertices is None else list(self._vertices)

    def next_waypoint(
        self,
        state: VehicleState,
        world: World,
        belief: Belief | None,
    ) -> tuple[float, float]:
        del belief  # Lawnmower does not use belief
        if self._vertices is None:
            self._vertices = _build_lawnmower_vertices(
                start=state.position,
                world=world,
                lane_spacing_m=self.lane_spacing_m,
                obs_radius_m=self.obs_radius_m,
            )
            self._vertex_idx = 0

        # Advance vertex pointer if already at the current target vertex
        while self._vertex_idx < len(self._vertices):
            vx, vy = self._vertices[self._vertex_idx]
            if float(np.hypot(vx - state.x, vy - state.y)) <= MIN_CANDIDATE_DIST_M:
                self._vertex_idx += 1
            else:
                break

        # If full sweep completed and budget still remains, reverse the sweep
        if self._vertex_idx >= len(self._vertices):
            self._vertices = list(reversed(self._vertices))
            self._vertex_idx = 1 if len(self._vertices) > 1 else 0

        tx, ty = self._vertices[self._vertex_idx]
        dx = tx - state.x
        dy = ty - state.y
        dist = float(np.hypot(dx, dy))
        if dist <= self.step_m + GEOM_EPS:
            self._vertex_idx += 1
            return world.clip_point(tx, ty)

        ratio = self.step_m / dist
        return world.clip_point(state.x + ratio * dx, state.y + ratio * dy)


class RandomStrategy:
    """Uniformly random waypoint selection over the shared candidate circle.

    # Spec 04, Sec. 4 (Strategy 2)
    """

    name: str = "random"

    def __init__(
        self,
        step_m: float,
        n_candidates: int,
        seed: int,
    ) -> None:
        self.step_m = float(step_m)
        self.n_candidates = int(n_candidates)
        self._rng = make_rng(seed)

    def next_waypoint(
        self,
        state: VehicleState,
        world: World,
        belief: Belief | None,
    ) -> tuple[float, float]:
        del belief  # Random does not use belief
        candidates = generate_candidates(state, world, self.step_m, self.n_candidates)
        idx = int(self._rng.integers(0, len(candidates)))
        return candidates[idx]


class _UtilityGreedyBase:
    """Shared greedy utility-per-meter planner over the candidate circle."""

    name: str = "utility_greedy"

    def __init__(
        self,
        step_m: float,
        n_candidates: int,
        obs_radius_m: float,
        seed: int,
    ) -> None:
        self.step_m = float(step_m)
        self.n_candidates = int(n_candidates)
        self.obs_radius_m = float(obs_radius_m)
        self._rng = make_rng(seed)

    def _select_field(self, belief: Belief) -> np.ndarray:
        raise NotImplementedError

    def next_waypoint(
        self,
        state: VehicleState,
        world: World,
        belief: Belief | None,
    ) -> tuple[float, float]:
        if belief is None:
            raise ValueError(f"{self.name} requires a non-None Belief.")
        utility_map = self._select_field(belief)
        candidates = generate_candidates(state, world, self.step_m, self.n_candidates)
        scores = np.array(
            [
                segment_utility(
                    state.position,
                    cand,
                    world,
                    state.observed_mask,
                    utility_map,
                    self.obs_radius_m,
                )
                for cand in candidates
            ],
            dtype=np.float64,
        )
        max_score = float(np.max(scores))
        best_indices = np.flatnonzero(scores >= max_score - TIE_ATOL)
        chosen = int(self._rng.choice(best_indices))
        return candidates[chosen]


class EntropyGreedyStrategy(_UtilityGreedyBase):
    """Greedy planner maximizing unobserved predictive entropy per meter.

    # Spec 04, Sec. 4 (Strategy 3)
    """

    name: str = "entropy_greedy"

    def _select_field(self, belief: Belief) -> np.ndarray:
        return belief.entropy


class BALDGreedyStrategy(_UtilityGreedyBase):
    """Greedy planner maximizing unobserved BALD mutual information per meter.

    # Houlsby et al. 2011; Shields et al. 2020, Sec. III-B; Spec 04, Sec. 4 (Strategy 4)
    """

    name: str = "bald_greedy"

    def _select_field(self, belief: Belief) -> np.ndarray:
        return belief.mutual_info


class IBVGreedyStrategy(_UtilityGreedyBase):
    """Greedy planner maximizing unobserved map-wide IBV variance reduction per meter.

    # Anyosa, Eidsvik & Pizarro 2023; docs/specs/05c-ibv.md, Sec. 2 & Sec. 2.2
    """

    name: str = "ibv_greedy"

    def _select_field(self, belief: Belief) -> np.ndarray:
        if belief.extras is None or "ibv" not in belief.extras:
            raise ValueError(
                "ibv_greedy requires belief.extras['ibv']; pass an IBV belief_hook to run_mission."
            )
        return belief.extras["ibv"]


class IBVv2GreedyStrategy(IBVGreedyStrategy):
    """Greedy planner on the corrected IBV utility ``u1`` (docs/specs/05c-ibv.md, Sec. 11.1).

    Same loop as :class:`IBVGreedyStrategy`; the hook fills ``extras['ibv']`` with ``version='v2'``.
    """

    name: str = "ibv_v2"


class BVGreedyStrategy(_UtilityGreedyBase):
    """Greedy planner on instantaneous Bernoulli variance ``sum_k p_k (1 - p_k)`` (Sec. 11.2)."""

    name: str = "bv_greedy"

    def _select_field(self, belief: Belief) -> np.ndarray:
        probs = np.asarray(belief.probs, dtype=np.float64)
        return np.sum(probs * (1.0 - probs), axis=-1)


class ThesisHybridStrategy:
    """Distance-discounted block-entropy global goal + local entropy-guided step.

    Every ``replan_m`` meters, partitions the world into ``goal_block_m`` squares and
    selects the block center maximizing ``mean_entropy(block) * exp(-dist / goal_len_m)``
    (averaging unobserved valid entropy per valid cell in the block so already-surveyed
    blocks decay cleanly). Local waypoints maximize:

        ``progress_weight * progress_norm + entropy_weight * local_entropy_norm``

    # Emre MSc thesis entropy-driven planner adaptation; Spec 04, Sec. 4 (Strategy 5)
    """

    name: str = "thesis_hybrid"

    def __init__(
        self,
        step_m: float,
        n_candidates: int,
        obs_radius_m: float,
        replan_m: float,
        goal_block_m: float,
        goal_len_m: float,
        seed: int,
        progress_weight: float = DEFAULT_THESIS_PROGRESS_WEIGHT,
        entropy_weight: float = DEFAULT_THESIS_ENTROPY_WEIGHT,
    ) -> None:
        if replan_m <= 0.0:
            raise ValueError(f"replan_m must be positive, got {replan_m}.")
        if goal_block_m <= 0.0:
            raise ValueError(f"goal_block_m must be positive, got {goal_block_m}.")
        if goal_len_m <= 0.0:
            raise ValueError(f"goal_len_m must be positive, got {goal_len_m}.")

        self.step_m = float(step_m)
        self.n_candidates = int(n_candidates)
        self.obs_radius_m = float(obs_radius_m)
        self.replan_m = float(replan_m)
        self.goal_block_m = float(goal_block_m)
        self.goal_len_m = float(goal_len_m)
        self.progress_weight = float(progress_weight)
        self.entropy_weight = float(entropy_weight)
        self._rng = make_rng(seed)

        self._current_goal: tuple[float, float] | None = None
        self._current_goal_block: tuple[int, int] | None = None
        self._visited_blocks: set[tuple[int, int]] = set()
        self._last_replan_dist_m: float = -np.inf

    @property
    def current_goal(self) -> tuple[float, float] | None:
        """Current global goal ``(x, y)`` in meters (``None`` before first replan)."""
        return self._current_goal

    def _score_all_blocks(
        self,
        pos_x: float,
        pos_y: float,
        observed_mask: np.ndarray,
        visited_blocks: set[tuple[int, int]],
        world: World,
        entropy: np.ndarray,
        *,
        skip_visited: bool,
    ) -> list[tuple[float, tuple[float, float], tuple[int, int]]]:
        """Score all candidate goal blocks without RNG or state mutation.

        Returns ``(score, (gx, gy), (bi, bj))`` tuples in canonical ``(bi, bj)``
        iteration order. Used both by :meth:`select_global_goal` (bit-identical to M4/M5)
        and by rollout base-policy simulation (Spec 06, Sec. 2.2).
        """
        block_px = max(1, int(round(self.goal_block_m / world.cell_m)))
        xs, ys = world.cell_center_axes()
        scored: list[tuple[float, tuple[float, float], tuple[int, int]]] = []
        for bi, r0 in enumerate(range(0, world.height, block_px)):
            r1 = min(world.height, r0 + block_px)
            for bj, c0 in enumerate(range(0, world.width, block_px)):
                if skip_visited and (bi, bj) in visited_blocks:
                    continue
                c1 = min(world.width, c0 + block_px)
                block_valid = world.valid[r0:r1, c0:c1]
                n_valid = int(np.sum(block_valid))
                if n_valid == 0:
                    continue

                block_unobs = block_valid & (~observed_mask[r0:r1, c0:c1])
                if np.any(block_unobs):
                    mean_ent = float(np.sum(entropy[r0:r1, c0:c1][block_unobs])) / n_valid
                else:
                    mean_ent = 0.0

                rel_r, rel_c = np.nonzero(block_valid)
                gx = float(np.mean(xs[c0 + rel_c]))
                gy = float(np.mean(ys[r0 + rel_r]))
                dist = float(np.hypot(gx - pos_x, gy - pos_y))
                score = mean_ent * float(np.exp(-dist / self.goal_len_m))
                scored.append((score, (gx, gy), (bi, bj)))
        return scored

    def _cell_utility(
        self,
        state: VehicleState,
        world: World,
        belief: Belief,
    ) -> np.ndarray:
        """Per-cell utility map ``u(c)`` of shape ``(H, W)`` (default: ``belief.entropy``).

        Subclasses (e.g. M7 ``FCoverHybridStrategy``) override this hook to replace
        the per-cell utility while keeping block scoring, distance discounting, local
        waypoint selection, and RNG stream bit-identical to ``ThesisHybridStrategy``.
        """
        del state, world
        return belief.entropy

    def select_global_goal(
        self,
        state: VehicleState,
        world: World,
        belief: Belief,
    ) -> tuple[float, float]:
        """Select global goal block center maximizing distance-discounted mean utility.

        Blocks whose centers have already been reached are skipped until all valid
        blocks have been visited, preventing oscillation around a reached block center.
        """
        utility_map = self._cell_utility(state, world, belief)

        def _best_from(skip_visited: bool) -> list[tuple[tuple[float, float], tuple[int, int]]]:
            scored = self._score_all_blocks(
                state.x,
                state.y,
                state.observed_mask,
                self._visited_blocks,
                world,
                utility_map,
                skip_visited=skip_visited,
            )
            best_score = -1.0
            best: list[tuple[tuple[float, float], tuple[int, int]]] = []
            for score, goal_xy, block_idx in scored:
                if score > best_score + TIE_ATOL:
                    best_score = score
                    best = [(goal_xy, block_idx)]
                elif abs(score - best_score) <= TIE_ATOL:
                    best.append((goal_xy, block_idx))
            return best

        best_entries = _best_from(skip_visited=True)
        if not best_entries:
            self._visited_blocks.clear()
            best_entries = _best_from(skip_visited=False)
        if not best_entries:
            self._current_goal_block = None
            return (0.5 * world.width_m, 0.5 * world.height_m)

        chosen_idx = int(self._rng.integers(0, len(best_entries)))
        goal_xy, block_idx = best_entries[chosen_idx]
        self._current_goal_block = block_idx
        return world.clip_point(*goal_xy)

    def next_waypoint(
        self,
        state: VehicleState,
        world: World,
        belief: Belief | None,
    ) -> tuple[float, float]:
        if belief is None:
            raise ValueError("thesis_hybrid requires a non-None Belief.")

        arrived = False
        if self._current_goal is not None:
            dist_to_goal = float(
                np.hypot(self._current_goal[0] - state.x, self._current_goal[1] - state.y)
            )
            if dist_to_goal <= self.step_m + GEOM_EPS:
                arrived = True
                if self._current_goal_block is not None:
                    self._visited_blocks.add(self._current_goal_block)

        need_replan = (
            self._current_goal is None
            or arrived
            or (state.total_distance_m - self._last_replan_dist_m) >= self.replan_m - GEOM_EPS
        )
        if need_replan:
            self._current_goal = self.select_global_goal(state, world, belief)
            self._last_replan_dist_m = state.total_distance_m

        assert self._current_goal is not None
        goal_x, goal_y = self._current_goal
        utility_map = self._cell_utility(state, world, belief)

        candidates = generate_candidates(state, world, self.step_m, self.n_candidates)
        d_curr = float(np.hypot(goal_x - state.x, goal_y - state.y))

        progress = np.empty(len(candidates), dtype=np.float64)
        local_utils = np.empty(len(candidates), dtype=np.float64)
        for i, cand in enumerate(candidates):
            d_cand = float(np.hypot(goal_x - cand[0], goal_y - cand[1]))
            progress[i] = (d_curr - d_cand) / self.step_m
            local_utils[i] = segment_utility(
                state.position,
                cand,
                world,
                state.observed_mask,
                utility_map,
                self.obs_radius_m,
            )

        max_util = float(np.max(local_utils))
        if max_util > TIE_ATOL:
            local_norm = local_utils / max_util
        else:
            local_norm = np.zeros_like(local_utils)

        combined = self.progress_weight * progress + self.entropy_weight * local_norm
        max_combined = float(np.max(combined))
        best_indices = np.flatnonzero(combined >= max_combined - TIE_ATOL)
        chosen = int(self._rng.choice(best_indices))
        return candidates[chosen]


STRATEGY_NAMES: tuple[str, ...] = (
    "lawnmower",
    "random",
    "entropy_greedy",
    "bald_greedy",
    "thesis_hybrid",
)


def make_strategy(
    name: str,
    *,
    step_m: float,
    n_candidates: int,
    obs_radius_m: float,
    lane_spacing_m: float,
    replan_m: float,
    goal_block_m: float,
    goal_len_m: float,
    seed: int,
    progress_weight: float = DEFAULT_THESIS_PROGRESS_WEIGHT,
    entropy_weight: float = DEFAULT_THESIS_ENTROPY_WEIGHT,
    rollout_n_goal_candidates: int = 12,
    rollout_depth: int = 3,
    rollout_gamma: float = 1.0,
    rollout_n_label_samples: int = 0,
    rollout_eta_max: float = 0.5,
    fcover_k_clusters: int = 32,
    fcover_m_scale: float = 10.0,
    fcover_kmeans_seed: int = 0,
    fcover_kmeans_n_init: int = 4,
    cover_rho: float = 0.5,
    budget_m: float = 8000.0,
    lane_spacing_tol_m: float = 1.0,
) -> Strategy:
    """Factory returning a configured :class:`Strategy` by canonical name."""
    if name == "lawnmower":
        return LawnmowerStrategy(
            lane_spacing_m=lane_spacing_m,
            step_m=step_m,
            obs_radius_m=obs_radius_m,
        )
    if name == "random":
        return RandomStrategy(step_m=step_m, n_candidates=n_candidates, seed=seed)
    if name == "entropy_greedy":
        return EntropyGreedyStrategy(
            step_m=step_m,
            n_candidates=n_candidates,
            obs_radius_m=obs_radius_m,
            seed=seed,
        )
    if name == "bald_greedy":
        return BALDGreedyStrategy(
            step_m=step_m,
            n_candidates=n_candidates,
            obs_radius_m=obs_radius_m,
            seed=seed,
        )
    if name in ("ibv_v2", "bv_greedy"):
        cls = IBVv2GreedyStrategy if name == "ibv_v2" else BVGreedyStrategy
        return cls(
            step_m=step_m,
            n_candidates=n_candidates,
            obs_radius_m=obs_radius_m,
            seed=seed,
        )
    if name == "ibv_greedy":
        return IBVGreedyStrategy(
            step_m=step_m,
            n_candidates=n_candidates,
            obs_radius_m=obs_radius_m,
            seed=seed,
        )
    if name == "thesis_hybrid":
        return ThesisHybridStrategy(
            step_m=step_m,
            n_candidates=n_candidates,
            obs_radius_m=obs_radius_m,
            replan_m=replan_m,
            goal_block_m=goal_block_m,
            goal_len_m=goal_len_m,
            seed=seed,
            progress_weight=progress_weight,
            entropy_weight=entropy_weight,
        )
    if name in ("rollout_hybrid", "rollout_hybrid_d1", "rollout_hybrid_lab"):
        from benthic.ipp.rollout import RolloutHybridStrategy

        if name == "rollout_hybrid":
            depth = rollout_depth
            n_lab = rollout_n_label_samples
        elif name == "rollout_hybrid_d1":
            depth = 1
            n_lab = 0
        else:
            depth = rollout_depth
            n_lab = rollout_n_label_samples if rollout_n_label_samples > 0 else 4
        strat = RolloutHybridStrategy(
            step_m=step_m,
            n_candidates=n_candidates,
            obs_radius_m=obs_radius_m,
            replan_m=replan_m,
            goal_block_m=goal_block_m,
            goal_len_m=goal_len_m,
            seed=seed,
            progress_weight=progress_weight,
            entropy_weight=entropy_weight,
            n_goal_candidates=rollout_n_goal_candidates,
            depth=depth,
            gamma=rollout_gamma,
            n_label_samples=n_lab,
            eta_max=rollout_eta_max,
        )
        strat.name = name
        return strat
    if name in ("fcover_hybrid", "fcover_ent_hybrid"):
        from benthic.ipp.fcover import FCoverEntHybridStrategy, FCoverHybridStrategy

        cls = FCoverHybridStrategy if name == "fcover_hybrid" else FCoverEntHybridStrategy
        return cls(
            step_m=step_m,
            n_candidates=n_candidates,
            obs_radius_m=obs_radius_m,
            replan_m=replan_m,
            goal_block_m=goal_block_m,
            goal_len_m=goal_len_m,
            seed=seed,
            progress_weight=progress_weight,
            entropy_weight=entropy_weight,
            k_clusters=fcover_k_clusters,
            m_scale=fcover_m_scale,
            kmeans_seed=fcover_kmeans_seed,
            kmeans_n_init=fcover_kmeans_n_init,
        )
    if name == "cover_then_adapt":
        from benthic.ipp.fcover import CoverThenAdaptStrategy

        return CoverThenAdaptStrategy(
            step_m=step_m,
            n_candidates=n_candidates,
            obs_radius_m=obs_radius_m,
            replan_m=replan_m,
            goal_block_m=goal_block_m,
            goal_len_m=goal_len_m,
            seed=seed,
            budget_m=budget_m,
            rho=cover_rho,
            lane_spacing_tol_m=lane_spacing_tol_m,
            progress_weight=progress_weight,
            entropy_weight=entropy_weight,
        )
    raise ValueError(f"Unknown IPP strategy {name!r}; expected one of {STRATEGY_NAMES}.")
