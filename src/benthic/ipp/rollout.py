"""Non-myopic rollout planner (M6) and cheap RBF belief update proxy.

Implements :class:`RolloutHybridStrategy` (subclass of :class:`ThesisHybridStrategy`
overriding only global goal selection) and :func:`cheap_belief_update` for the
secondary label-sampling variant (``rollout_hybrid_lab``).

References:
    - Garnett (2023), *Bayesian Optimization*, Sec. 5 & Sec. 11.11.
    - Kochenderfer, Wheeler & Wray (2022), *Algorithms for Decision Making*, Sec. 9.2–9.9.
    - Cressie (1993), *Statistics for Spatial Data*, Sec. 5.6.1.
    - docs/specs/06-rollout.md (pre-registered 2026-12-14).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from benthic.common.seed import make_rng
from benthic.ipp.strategies import (
    DEFAULT_THESIS_ENTROPY_WEIGHT,
    DEFAULT_THESIS_PROGRESS_WEIGHT,
    TIE_ATOL,
    Belief,
    ThesisHybridStrategy,
)
from benthic.ipp.vehicle import GEOM_EPS, VehicleState, observed_cells_along_segment
from benthic.ipp.world import World
from benthic.models.base import ProbClassifier
from benthic.models.metrics import predictive_entropy

DEFAULT_ROLLOUT_CANDIDATES: int = 12
DEFAULT_ROLLOUT_DEPTH: int = 3
DEFAULT_ROLLOUT_GAMMA: float = 1.0
DEFAULT_ROLLOUT_ETA_MAX: float = 0.5
DEFAULT_CHEAP_UPDATE_CHUNK_SIZE: int = 4096
LABEL_SAMPLE_SEED_OFFSET: int = 10_000
CLIP_SHORT_TOL_M: float = 1e-6
MAX_ZERO_DIST_STEPS: int = 32


def extract_gp_ard_extras(model: ProbClassifier) -> dict[str, np.ndarray]:
    """Extract standardized-space ARD lengthscale geometric mean and scaler stats from SVGP.

    For a fitted :class:`benthic.models.gp.SparseGPClassifier`, returns:
        - ``ard_lengthscale``: shape ``(1,)``, geometric mean of all ``(K, F)`` ARD
          lengthscales in the standardized feature space (Spec 06, Sec. 3).
        - ``feat_mean``: shape ``(F,)``, standardization mean from the last refit.
        - ``feat_std``: shape ``(F,)``, standardization std from the last refit.

    For non-SVGP models (e.g. unit-test placeholders), returns an empty dict.
    """
    from benthic.models.gp import SparseGPClassifier

    if not isinstance(model, SparseGPClassifier):
        return {}
    if model._model is None or model._mean is None or model._std is None:
        return {}
    ls_raw = (
        model._model.covar_module.base_kernel.lengthscale.detach()
        .to(dtype=model._model.covar_module.base_kernel.lengthscale.dtype)
        .cpu()
        .numpy()
        .astype(np.float64)
        .ravel()
    )
    ls_pos = np.maximum(ls_raw, 1e-12)
    ell = float(np.exp(np.mean(np.log(ls_pos))))
    return {
        "ard_lengthscale": np.array([ell], dtype=np.float64),
        "feat_mean": np.asarray(model._mean, dtype=np.float64).copy(),
        "feat_std": np.asarray(model._std, dtype=np.float64).copy(),
    }


def cheap_belief_update(
    probs: np.ndarray,
    feats: np.ndarray,
    observed_idx: np.ndarray,
    sampled_labels: np.ndarray,
    lengthscale: float,
    eta_max: float = DEFAULT_ROLLOUT_ETA_MAX,
    *,
    chunk_size: int = DEFAULT_CHEAP_UPDATE_CHUNK_SIZE,
    feats_sq: np.ndarray | None = None,
) -> np.ndarray:
    """Pull cell class probabilities toward sampled labels via feature-space RBF kernel.

    For each cell ``c``:
        - ``k(c, j) = exp(-||x_c - x_j||^2 / (2 * lengthscale^2))`` for ``j in observed_idx``
        - ``j* = argmax_j k(c, j)``
        - ``eta_c = eta_max * max_j k(c, j)``
        - ``p_c <- (1 - eta_c) * p_c + eta_c * onehot(y_{j*})``

    Computed in row chunks to bound memory for 200x200 windows x ~100 observed cells.

    # docs/specs/06-rollout.md, Sec. 3
    """
    p = np.asarray(probs, dtype=np.float64)
    x = np.asarray(feats, dtype=np.float64)
    obs_idx = np.asarray(observed_idx, dtype=np.int64).ravel()
    y_samp = np.asarray(sampled_labels, dtype=np.int64).ravel()

    if p.ndim != 2:
        raise ValueError(f"probs must have shape (N, K), got {p.shape}.")
    if x.ndim != 2 or x.shape[0] != p.shape[0]:
        raise ValueError(f"feats must have shape (N, F) matching probs {p.shape}, got {x.shape}.")
    if obs_idx.size != y_samp.size:
        raise ValueError(
            f"observed_idx ({obs_idx.size}) and sampled_labels ({y_samp.size}) must match."
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

    out = p.copy()
    if obs_idx.size == 0 or eta_max <= 0.0 or lengthscale <= 0.0:
        return out

    n_cells = p.shape[0]
    x_obs = x[obs_idx]
    b_sq = np.sum(x_obs * x_obs, axis=1)
    a_sq_all = np.sum(x * x, axis=1) if feats_sq is None else np.asarray(feats_sq, dtype=np.float64)
    inv_two_l2 = 1.0 / (2.0 * float(lengthscale) * float(lengthscale))

    for start in range(0, n_cells, chunk_size):
        end = min(start + chunk_size, n_cells)
        x_chunk = x[start:end]
        a_sq = a_sq_all[start:end]
        sq_dists = a_sq[:, None] + b_sq[None, :] - 2.0 * (x_chunk @ x_obs.T)
        np.maximum(sq_dists, 0.0, out=sq_dists)

        j_star = np.argmin(sq_dists, axis=1)
        row_arange = np.arange(end - start)
        min_sq = sq_dists[row_arange, j_star]
        eta = float(eta_max) * np.exp(-min_sq * inv_two_l2)

        p_chunk = (1.0 - eta[:, None]) * p[start:end]
        p_chunk[row_arange, y_samp[j_star]] += eta
        out[start:end] = p_chunk

    return out


class RolloutHybridStrategy(ThesisHybridStrategy):
    """Non-myopic rollout planner extending :class:`ThesisHybridStrategy` global goal selection.

    Local waypoint selection, replanning trigger (``replan_m`` or goal arrival),
    visited-block tracking, and base RNG are inherited unchanged from
    :class:`ThesisHybridStrategy`.

    When ``n_goal_candidates == 1``, delegates directly to
    ``ThesisHybridStrategy.select_global_goal`` for bit-exact equivalence (Spec §2.5, T5r.1).

    # Garnett 2023, Sec. 5 & 11.11; Kochenderfer et al. 2022, Sec. 9.2-9.9;
    # docs/specs/06-rollout.md, Sec. 2 & 3
    """

    name: str = "rollout_hybrid"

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
        n_goal_candidates: int = DEFAULT_ROLLOUT_CANDIDATES,
        depth: int = DEFAULT_ROLLOUT_DEPTH,
        gamma: float = DEFAULT_ROLLOUT_GAMMA,
        n_label_samples: int = 0,
        eta_max: float = DEFAULT_ROLLOUT_ETA_MAX,
        cheap_update_chunk_size: int = DEFAULT_CHEAP_UPDATE_CHUNK_SIZE,
    ) -> None:
        super().__init__(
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
        if n_goal_candidates < 1:
            raise ValueError(f"n_goal_candidates must be >= 1, got {n_goal_candidates}.")
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}.")
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}.")
        if n_label_samples < 0:
            raise ValueError(f"n_label_samples must be >= 0, got {n_label_samples}.")
        if not (0.0 <= eta_max <= 1.0):
            raise ValueError(f"eta_max must be in [0, 1], got {eta_max}.")

        self.n_goal_candidates: int = int(n_goal_candidates)
        self.depth: int = int(depth)
        self.gamma: float = float(gamma)
        self.n_label_samples: int = int(n_label_samples)
        self.eta_max: float = float(eta_max)
        self.cheap_update_chunk_size: int = int(cheap_update_chunk_size)
        self._label_rng = make_rng(int(seed) + LABEL_SAMPLE_SEED_OFFSET)

        self._replan_times_s: list[float] = []
        self.last_candidate_sim_stats: list[dict[str, Any]] = []

    @property
    def replan_times_s(self) -> list[float]:
        """Wall-clock durations (seconds) of all global goal replans so far."""
        return list(self._replan_times_s)

    @property
    def mean_replan_time_s(self) -> float:
        """Mean wall-clock duration (seconds) per global goal replan so far."""
        if not self._replan_times_s:
            return float("nan")
        return float(np.mean(self._replan_times_s))

    def _select_base_policy_goal(
        self,
        pos_x: float,
        pos_y: float,
        virt_mask: np.ndarray,
        virt_visited: set[tuple[int, int]],
        world: World,
        entropy_map: np.ndarray,
    ) -> tuple[tuple[float, float] | None, tuple[int, int] | None]:
        """Deterministic thesis_hybrid goal selection for rollout base policy (no RNG).

        Ties are broken by canonical ``(bi, bj)`` block order (first block wins).
        """
        scored = self._score_all_blocks(
            pos_x,
            pos_y,
            virt_mask,
            virt_visited,
            world,
            entropy_map,
            skip_visited=True,
        )
        if not scored:
            virt_visited.clear()
            scored = self._score_all_blocks(
                pos_x,
                pos_y,
                virt_mask,
                virt_visited,
                world,
                entropy_map,
                skip_visited=False,
            )
        if not scored:
            return None, None

        best_score = -1.0
        best_xy: tuple[float, float] | None = None
        best_block: tuple[int, int] | None = None
        for score, goal_xy, block_idx in scored:
            if score > best_score + TIE_ATOL:
                best_score = score
                best_xy = goal_xy
                best_block = block_idx
        assert best_xy is not None and best_block is not None
        return world.clip_point(*best_xy), best_block

    def _simulate_horizon(
        self,
        *,
        virt_x: float,
        virt_y: float,
        virt_mask: np.ndarray,
        virt_visited: set[tuple[int, int]],
        start_dist: float,
        target_dist: float,
        world: World,
        entropy_map: np.ndarray,
        initial_goal: tuple[float, float] | None,
        initial_goal_block: tuple[int, int] | None,
        dist_since_replan: float,
        collect_new_cells: bool = False,
    ) -> tuple[
        float,
        float,
        float,
        float,
        bool,
        tuple[float, float] | None,
        tuple[int, int] | None,
        float,
        list[np.ndarray],
        list[np.ndarray],
    ]:
        """Simulate straight-line motion under base policy from ``start_dist`` to ``target_dist``.

        Updates ``virt_mask`` and ``virt_visited`` in place (caller supplies copies).
        Splits movement at 300 m slice boundaries so ``gamma**(slice_idx)`` weighting and
        equal-horizon accounting (Spec §2.2 & T5r.6) are exact.
        """
        seg_len = self.replan_m
        cur_dist = float(start_dist)
        value = 0.0
        clipped_short = False
        goal = initial_goal
        goal_block = initial_goal_block
        since_replan = float(dist_since_replan)
        new_rows_list: list[np.ndarray] = []
        new_cols_list: list[np.ndarray] = []
        zero_steps = 0

        while cur_dist < target_dist - GEOM_EPS:
            if goal is None or since_replan >= seg_len - GEOM_EPS:
                goal, goal_block = self._select_base_policy_goal(
                    virt_x, virt_y, virt_mask, virt_visited, world, entropy_map
                )
                since_replan = 0.0
                if goal is None:
                    break

            dx = goal[0] - virt_x
            dy = goal[1] - virt_y
            dist_to_goal = float(np.hypot(dx, dy))

            if dist_to_goal <= GEOM_EPS:
                if goal_block is not None:
                    virt_visited.add(goal_block)
                goal = None
                goal_block = None
                zero_steps += 1
                if zero_steps > MAX_ZERO_DIST_STEPS:
                    break
                continue
            zero_steps = 0

            slice_idx = int(np.floor((cur_dist + GEOM_EPS) / seg_len))
            next_slice_dist = (slice_idx + 1) * seg_len
            rem_horizon = target_dist - cur_dist
            rem_slice = max(GEOM_EPS, next_slice_dist - cur_dist)
            rem_replan = max(GEOM_EPS, seg_len - since_replan)
            max_step = min(rem_horizon, rem_slice, rem_replan)

            if dist_to_goal <= max_step + GEOM_EPS:
                nx, ny = world.clip_point(goal[0], goal[1])
                arrived = True
                planned_step = dist_to_goal
            else:
                ratio = max_step / dist_to_goal
                nx, ny = world.clip_point(virt_x + ratio * dx, virt_y + ratio * dy)
                arrived = False
                planned_step = max_step

            d_moved = float(np.hypot(nx - virt_x, ny - virt_y))
            if d_moved < planned_step - CLIP_SHORT_TOL_M:
                clipped_short = True

            rows, cols = observed_cells_along_segment(
                (virt_x, virt_y), (nx, ny), world, self.obs_radius_m
            )
            if rows.size > 0:
                is_new = ~virt_mask[rows, cols]
                if np.any(is_new):
                    nr = rows[is_new]
                    nc = cols[is_new]
                    virt_mask[nr, nc] = True
                    weight = self.gamma**slice_idx
                    value += weight * float(np.sum(entropy_map[nr, nc]))
                    if collect_new_cells:
                        new_rows_list.append(nr)
                        new_cols_list.append(nc)

            virt_x, virt_y = nx, ny
            cur_dist += d_moved
            since_replan += d_moved

            if arrived:
                if goal_block is not None:
                    virt_visited.add(goal_block)
                goal = None
                goal_block = None
                since_replan = 0.0

            if d_moved <= GEOM_EPS:
                break

        return (
            value,
            virt_x,
            virt_y,
            cur_dist,
            clipped_short,
            goal,
            goal_block,
            since_replan,
            new_rows_list,
            new_cols_list,
        )

    def select_global_goal(
        self,
        state: VehicleState,
        world: World,
        belief: Belief,
    ) -> tuple[float, float]:
        """Select global goal via D-segment rollout over top-G thesis_hybrid candidates."""
        t0 = time.perf_counter()

        # Spec 06 §2.5: G == 1 uses exact ThesisHybridStrategy code path and RNG stream
        if self.n_goal_candidates == 1:
            goal = super().select_global_goal(state, world, belief)
            self._replan_times_s.append(time.perf_counter() - t0)
            self.last_candidate_sim_stats = []
            return goal

        scored = self._score_all_blocks(
            state.x,
            state.y,
            state.observed_mask,
            self._visited_blocks,
            world,
            belief.entropy,
            skip_visited=True,
        )
        if not scored:
            self._visited_blocks.clear()
            scored = self._score_all_blocks(
                state.x,
                state.y,
                state.observed_mask,
                self._visited_blocks,
                world,
                belief.entropy,
                skip_visited=False,
            )
        if not scored:
            self._current_goal_block = None
            self._replan_times_s.append(time.perf_counter() - t0)
            self.last_candidate_sim_stats = []
            return (0.5 * world.width_m, 0.5 * world.height_m)

        # Stable descending sort by thesis_hybrid score; take top G candidates (Spec §2.1)
        scored.sort(key=lambda item: -item[0])
        candidates = scored[: self.n_goal_candidates]

        seg_len = self.replan_m
        horizon_m = float(self.depth) * seg_len
        use_lab = self.n_label_samples > 0 and self.depth > 1

        # Precompute standardized valid-cell features once per replan for _lab (Spec §3)
        valid_rows: np.ndarray | None = None
        valid_cols: np.ndarray | None = None
        cell_to_valid: np.ndarray | None = None
        probs_valid: np.ndarray | None = None
        feats_valid_std: np.ndarray | None = None
        feats_valid_sq: np.ndarray | None = None
        ell: float = 1.0
        if use_lab:
            valid_rows, valid_cols = np.nonzero(world.valid)
            cell_to_valid = np.full((world.height, world.width), -1, dtype=np.int64)
            cell_to_valid[valid_rows, valid_cols] = np.arange(valid_rows.size, dtype=np.int64)
            probs_valid = np.asarray(belief.probs[valid_rows, valid_cols], dtype=np.float64)
            feats_raw = np.asarray(world.features[valid_rows, valid_cols], dtype=np.float64)
            extras = belief.extras or {}
            if "ard_lengthscale" in extras and extras["ard_lengthscale"].size > 0:
                ell = float(extras["ard_lengthscale"].ravel()[0])
            if "feat_mean" in extras and "feat_std" in extras:
                feats_valid_std = (feats_raw - extras["feat_mean"]) / extras["feat_std"]
            else:
                feats_valid_std = feats_raw
            feats_valid_sq = np.sum(feats_valid_std * feats_valid_std, axis=1)

        values: list[float] = []
        sim_stats: list[dict[str, Any]] = []

        for th_score, cand_xy, cand_block in candidates:
            virt_mask = state.observed_mask.copy()
            virt_visited = set(self._visited_blocks)
            clipped_cand = world.clip_point(*cand_xy)

            # Segment 1: [0, min(seg_len, horizon_m)]
            seg1_target = min(seg_len, horizon_m)
            (
                v_seg1,
                vx,
                vy,
                cur_dist,
                clipped_short,
                next_goal,
                next_goal_block,
                since_replan,
                nr_list,
                nc_list,
            ) = self._simulate_horizon(
                virt_x=state.x,
                virt_y=state.y,
                virt_mask=virt_mask,
                virt_visited=virt_visited,
                start_dist=0.0,
                target_dist=seg1_target,
                world=world,
                entropy_map=belief.entropy,
                initial_goal=clipped_cand,
                initial_goal_block=cand_block,
                dist_since_replan=0.0,
                collect_new_cells=use_lab,
            )

            if self.depth == 1 or cur_dist >= horizon_m - GEOM_EPS:
                total_val = v_seg1
                final_dist = cur_dist
                any_clipped = clipped_short
            elif not use_lab:
                (
                    v_rest,
                    _vx,
                    _vy,
                    final_dist,
                    rest_clipped,
                    _g,
                    _gb,
                    _sr,
                    _nr,
                    _nc,
                ) = self._simulate_horizon(
                    virt_x=vx,
                    virt_y=vy,
                    virt_mask=virt_mask,
                    virt_visited=virt_visited,
                    start_dist=cur_dist,
                    target_dist=horizon_m,
                    world=world,
                    entropy_map=belief.entropy,
                    initial_goal=next_goal,
                    initial_goal_block=next_goal_block,
                    dist_since_replan=since_replan,
                    collect_new_cells=False,
                )
                total_val = v_seg1 + v_rest
                any_clipped = clipped_short or rest_clipped
            else:
                assert (
                    valid_rows is not None
                    and valid_cols is not None
                    and cell_to_valid is not None
                    and probs_valid is not None
                    and feats_valid_std is not None
                    and feats_valid_sq is not None
                )
                if nr_list:
                    seg1_r = np.concatenate(nr_list)
                    seg1_c = np.concatenate(nc_list)
                    obs_valid_idx = cell_to_valid[seg1_r, seg1_c]
                    obs_valid_idx = obs_valid_idx[obs_valid_idx >= 0]
                else:
                    obs_valid_idx = np.empty(0, dtype=np.int64)

                if obs_valid_idx.size == 0:
                    (
                        v_rest,
                        _vx,
                        _vy,
                        final_dist,
                        rest_clipped,
                        _g,
                        _gb,
                        _sr,
                        _nr,
                        _nc,
                    ) = self._simulate_horizon(
                        virt_x=vx,
                        virt_y=vy,
                        virt_mask=virt_mask,
                        virt_visited=virt_visited,
                        start_dist=cur_dist,
                        target_dist=horizon_m,
                        world=world,
                        entropy_map=belief.entropy,
                        initial_goal=next_goal,
                        initial_goal_block=next_goal_block,
                        dist_since_replan=since_replan,
                        collect_new_cells=False,
                    )
                    total_val = v_seg1 + v_rest
                    any_clipped = clipped_short or rest_clipped
                else:
                    obs_probs = probs_valid[obs_valid_idx]
                    cdf = np.cumsum(obs_probs, axis=1)
                    cdf[:, -1] = 1.0
                    rest_vals: list[float] = []
                    final_dists: list[float] = []
                    any_clipped = clipped_short
                    for _ in range(self.n_label_samples):
                        u = self._label_rng.random(obs_valid_idx.size)
                        y_samp = np.sum(u[:, None] > cdf, axis=1).astype(np.int64)
                        upd_probs = cheap_belief_update(
                            probs_valid,
                            feats_valid_std,
                            obs_valid_idx,
                            y_samp,
                            lengthscale=ell,
                            eta_max=self.eta_max,
                            chunk_size=self.cheap_update_chunk_size,
                            feats_sq=feats_valid_sq,
                        )
                        upd_ent = np.zeros((world.height, world.width), dtype=np.float64)
                        upd_ent[valid_rows, valid_cols] = predictive_entropy(upd_probs)
                        (
                            v_l,
                            _vx,
                            _vy,
                            d_l,
                            c_l,
                            _g,
                            _gb,
                            _sr,
                            _nr,
                            _nc,
                        ) = self._simulate_horizon(
                            virt_x=vx,
                            virt_y=vy,
                            virt_mask=virt_mask.copy(),
                            virt_visited=set(virt_visited),
                            start_dist=cur_dist,
                            target_dist=horizon_m,
                            world=world,
                            entropy_map=upd_ent,
                            initial_goal=next_goal,
                            initial_goal_block=next_goal_block,
                            dist_since_replan=since_replan,
                            collect_new_cells=False,
                        )
                        rest_vals.append(v_l)
                        final_dists.append(d_l)
                        if c_l:
                            any_clipped = True
                    total_val = v_seg1 + float(np.mean(rest_vals))
                    final_dist = float(np.mean(final_dists))

            values.append(total_val)
            sim_stats.append(
                {
                    "block": cand_block,
                    "thesis_score": th_score,
                    "value": total_val,
                    "sim_dist_m": final_dist,
                    "horizon_m": horizon_m,
                    "clipped_short": any_clipped,
                }
            )

        self.last_candidate_sim_stats = sim_stats

        # Spec 06 §2.4: argmax V(g), tie-break by thesis_hybrid score, then base RNG
        v_max = max(values)
        tied_v = [
            cand for cand, v in zip(candidates, values, strict=True) if abs(v - v_max) <= TIE_ATOL
        ]
        s_max = max(c[0] for c in tied_v)
        best_entries = [(c[1], c[2]) for c in tied_v if abs(c[0] - s_max) <= TIE_ATOL]

        chosen_idx = int(self._rng.integers(0, len(best_entries)))
        goal_xy, block_idx = best_entries[chosen_idx]
        self._current_goal_block = block_idx
        self._replan_times_s.append(time.perf_counter() - t0)
        return world.clip_point(*goal_xy)
