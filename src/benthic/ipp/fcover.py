"""Pre-mission acoustic feature-space coverage planners (M7).

Implements:
    - :func:`fit_feature_clusters`: pre-mission k-means++ clustering on standardized
      acoustic features (labels are never accessed).
    - :func:`compute_delta`: count-based under-sampling bonus ``1 / (1 + n_obs_k / m)``.
    - :class:`FCoverHybridStrategy`: ``ThesisHybridStrategy`` with ``u(c) = delta(c)``.
    - :class:`FCoverEntHybridStrategy`: ``u(c) = (H(c) / log K_class) * delta(c)``.
    - :class:`CoverThenAdaptStrategy`: first ``rho * B`` meters budget-matched lawnmower,
      then ``ThesisHybridStrategy`` from the handoff position and observed mask.

References:
    - Shields et al. (2023), pre-mission unsupervised acoustic exploration.
    - docs/specs/07-feature-cover.md (pre-registered 2026-12-14, SAPMA-1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from benthic.ipp.strategies import (
    DEFAULT_THESIS_ENTROPY_WEIGHT,
    DEFAULT_THESIS_PROGRESS_WEIGHT,
    Belief,
    LawnmowerStrategy,
    ThesisHybridStrategy,
    budget_matched_lane_spacing,
)
from benthic.ipp.vehicle import GEOM_EPS, VehicleState
from benthic.ipp.world import World

DEFAULT_FCOVER_K: int = 32
DEFAULT_FCOVER_M: float = 10.0
DEFAULT_KMEANS_SEED: int = 0
DEFAULT_KMEANS_N_INIT: int = 4
DEFAULT_COVER_RHO: float = 0.5
_MIN_STD: float = 1e-12


@dataclass(frozen=True)
class FeatureClusters:
    """Pre-mission feature-space clustering over valid cells of a window."""

    cluster_ids: np.ndarray  # shape (H, W), int64, -1 for invalid cells
    pi: np.ndarray  # shape (K,), float64, cluster proportions summing to 1.0
    counts: np.ndarray  # shape (K,), int64, valid cell count per cluster
    k_clusters: int


def fit_feature_clusters(
    feats: np.ndarray,
    valid: np.ndarray,
    *,
    K: int = DEFAULT_FCOVER_K,
    seed: int = DEFAULT_KMEANS_SEED,
    n_init: int = DEFAULT_KMEANS_N_INIT,
) -> FeatureClusters:
    """Fit k-means++ clusters on standardized valid-cell acoustic features (no labels).

    Raises :class:`ValueError` if any cluster is empty (``n_k == 0``; Spec 07 §4 STOP rule).

    # docs/specs/07-feature-cover.md, Sec. 2.1
    """
    x_arr = np.asarray(feats, dtype=np.float64)
    v_mask = np.asarray(valid, dtype=bool)
    if x_arr.ndim != 3:
        raise ValueError(f"feats must have shape (H, W, D), got {x_arr.shape}.")
    if v_mask.ndim != 2 or v_mask.shape != x_arr.shape[:2]:
        raise ValueError(f"valid shape {v_mask.shape} does not match feats {x_arr.shape[:2]}.")
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}.")

    rows, cols = np.nonzero(v_mask)
    n_valid = int(rows.size)
    if n_valid < K:
        raise ValueError(f"Only {n_valid} valid cells available for K={K} clusters.")

    x_valid = x_arr[rows, cols]
    mean = np.mean(x_valid, axis=0)
    std = np.std(x_valid, axis=0)
    std = np.where(std > _MIN_STD, std, 1.0)
    x_std = (x_valid - mean) / std

    km = KMeans(
        n_clusters=int(K),
        init="k-means++",
        n_init=int(n_init),
        random_state=int(seed),
    )
    labels_valid = km.fit_predict(x_std).astype(np.int64)
    counts = np.bincount(labels_valid, minlength=int(K)).astype(np.int64)
    if np.any(counts == 0):
        empty = np.flatnonzero(counts == 0).tolist()
        raise ValueError(f"Empty k-means cluster(s) encountered (n_k == 0): {empty}")

    cluster_ids = np.full(v_mask.shape, -1, dtype=np.int64)
    cluster_ids[rows, cols] = labels_valid
    pi = counts.astype(np.float64) / float(n_valid)
    return FeatureClusters(cluster_ids=cluster_ids, pi=pi, counts=counts, k_clusters=int(K))


def compute_delta(
    n_obs_per_cluster: np.ndarray,
    *,
    m: float = DEFAULT_FCOVER_M,
) -> np.ndarray:
    """Compute count-based under-sampling bonus ``delta_k = 1 / (1 + n_obs_k / m)``.

    # docs/specs/07-feature-cover.md, Sec. 2.2
    """
    if m <= 0.0:
        raise ValueError(f"m must be positive, got {m}.")
    n_obs = np.asarray(n_obs_per_cluster, dtype=np.float64)
    return 1.0 / (1.0 + n_obs / float(m))


def cluster_coverage_metrics(
    clusters: FeatureClusters,
    observed_mask: np.ndarray,
) -> tuple[int, float]:
    """Return ``(n_clusters_obs, pi_cover)`` for ``observed_mask`` against ``clusters``.

    # docs/specs/07-feature-cover.md, Sec. 6; AG-15
    """
    obs = np.asarray(observed_mask, dtype=bool)
    valid_obs = obs & (clusters.cluster_ids >= 0)
    if not np.any(valid_obs):
        return 0, 0.0
    cids = clusters.cluster_ids[valid_obs]
    counts = np.bincount(cids, minlength=clusters.k_clusters)
    covered = counts > 0
    return int(np.sum(covered)), float(np.sum(clusters.pi[covered]))


class FCoverHybridStrategy(ThesisHybridStrategy):
    """Feature-space coverage planner using ``u(c) = delta(c)`` inside ``ThesisHybridStrategy``.

    Clusters are fitted once from ``(world.features, world.valid)`` without accessing
    ``world.labels``. Per-cluster observation counts are updated incrementally so no
    cell is ever counted twice.

    # docs/specs/07-feature-cover.md, Sec. 2.3 (Strategy 1)
    """

    name: str = "fcover_hybrid"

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
        k_clusters: int = DEFAULT_FCOVER_K,
        m_scale: float = DEFAULT_FCOVER_M,
        kmeans_seed: int = DEFAULT_KMEANS_SEED,
        kmeans_n_init: int = DEFAULT_KMEANS_N_INIT,
        clusters: FeatureClusters | None = None,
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
        if k_clusters < 1:
            raise ValueError(f"k_clusters must be >= 1, got {k_clusters}.")
        if m_scale <= 0.0:
            raise ValueError(f"m_scale must be positive, got {m_scale}.")

        self.k_clusters: int = int(k_clusters)
        self.m_scale: float = float(m_scale)
        self.kmeans_seed: int = int(kmeans_seed)
        self.kmeans_n_init: int = int(kmeans_n_init)

        self._clusters: FeatureClusters | None = clusters
        self._counted_mask: np.ndarray | None = None
        self._n_obs_k: np.ndarray = np.zeros(self.k_clusters, dtype=np.int64)

    @property
    def clusters(self) -> FeatureClusters | None:
        """Fitted :class:`FeatureClusters` (available after first step or if pre-supplied)."""
        return self._clusters

    def _ensure_clusters(self, world: World) -> FeatureClusters:
        if self._clusters is None:
            self._clusters = fit_feature_clusters(
                world.features,
                world.valid,
                K=self.k_clusters,
                seed=self.kmeans_seed,
                n_init=self.kmeans_n_init,
            )
        if self._counted_mask is None:
            self._counted_mask = np.zeros((world.height, world.width), dtype=bool)
            self._n_obs_k = np.zeros(self._clusters.k_clusters, dtype=np.int64)
        return self._clusters

    def _sync_counts(self, observed_mask: np.ndarray, clusters: FeatureClusters) -> None:
        """Incrementally update ``_n_obs_k`` for newly observed valid cells only."""
        assert self._counted_mask is not None
        new_obs = observed_mask & (~self._counted_mask) & (clusters.cluster_ids >= 0)
        if np.any(new_obs):
            new_cids = clusters.cluster_ids[new_obs]
            self._n_obs_k += np.bincount(new_cids, minlength=clusters.k_clusters)
            self._counted_mask |= new_obs

    def _delta_map(self, state: VehicleState, world: World) -> np.ndarray:
        clusters = self._ensure_clusters(world)
        self._sync_counts(state.observed_mask, clusters)
        delta_k = compute_delta(self._n_obs_k, m=self.m_scale)
        u_map = np.zeros((world.height, world.width), dtype=np.float64)
        valid_c = clusters.cluster_ids >= 0
        u_map[valid_c] = delta_k[clusters.cluster_ids[valid_c]]
        return u_map

    def _cell_utility(
        self,
        state: VehicleState,
        world: World,
        belief: Belief,
    ) -> np.ndarray:
        del belief
        return self._delta_map(state, world)


class FCoverEntHybridStrategy(FCoverHybridStrategy):
    """Combined entropy + feature-space coverage planner: ``u(c) = (H(c) / log K) * delta(c)``.

    # docs/specs/07-feature-cover.md, Sec. 2.3 (Strategy 2)
    """

    name: str = "fcover_ent_hybrid"

    def _cell_utility(
        self,
        state: VehicleState,
        world: World,
        belief: Belief,
    ) -> np.ndarray:
        delta_map = self._delta_map(state, world)
        norm_ent = belief.entropy / float(np.log(world.n_classes))
        return norm_ent * delta_map


class CoverThenAdaptStrategy:
    """Two-phase ablation: budget-matched lawnmower for ``rho * B``, then ``ThesisHybridStrategy``.

    Phase 1 runs a budget-matched lawnmower computed with M5's
    :func:`budget_matched_lane_spacing` for ``remaining_m = rho * B - init_dist``,
    ending at ``total_distance_m = rho * B`` (exact step clipping on the boundary step).
    Phase 2 hands off seamlessly to :class:`ThesisHybridStrategy` from the exact ending
    position and accumulated ``state.observed_mask``.

    # docs/specs/07-feature-cover.md, Sec. 2.3 (Strategy 3) & SAPMA-1
    """

    name: str = "cover_then_adapt"

    def __init__(
        self,
        step_m: float,
        n_candidates: int,
        obs_radius_m: float,
        replan_m: float,
        goal_block_m: float,
        goal_len_m: float,
        seed: int,
        budget_m: float,
        rho: float = DEFAULT_COVER_RHO,
        lane_spacing_tol_m: float = 1.0,
        progress_weight: float = DEFAULT_THESIS_PROGRESS_WEIGHT,
        entropy_weight: float = DEFAULT_THESIS_ENTROPY_WEIGHT,
    ) -> None:
        if not (0.0 < rho < 1.0):
            raise ValueError(f"rho must be in (0, 1), got {rho}.")
        if budget_m <= 0.0:
            raise ValueError(f"budget_m must be positive, got {budget_m}.")

        self.step_m = float(step_m)
        self.obs_radius_m = float(obs_radius_m)
        self.budget_m = float(budget_m)
        self.rho = float(rho)
        self.switch_dist_m = float(rho) * float(budget_m)
        self.lane_spacing_tol_m = float(lane_spacing_tol_m)

        self._lawnmower: LawnmowerStrategy | None = None
        self._lane_spacing_m: float | None = None
        self._handoff_dist_m: float | None = None
        self._adapt = ThesisHybridStrategy(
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

    @property
    def lane_spacing_m(self) -> float | None:
        """Budget-matched lane spacing selected for the lawnmower phase."""
        return self._lane_spacing_m

    @property
    def handoff_dist_m(self) -> float | None:
        """Exact ``total_distance_m`` at which the strategy switched to ``thesis_hybrid``."""
        return self._handoff_dist_m

    def next_waypoint(
        self,
        state: VehicleState,
        world: World,
        belief: Belief | None,
    ) -> tuple[float, float]:
        rem_cover = self.switch_dist_m - state.total_distance_m
        if rem_cover > GEOM_EPS:
            if self._lawnmower is None:
                spacing = budget_matched_lane_spacing(
                    world=world,
                    start_xy=state.position,
                    remaining_m=rem_cover,
                    obs_radius_m=self.obs_radius_m,
                    tol_m=self.lane_spacing_tol_m,
                )
                self._lane_spacing_m = float(spacing)
                self._lawnmower = LawnmowerStrategy(
                    lane_spacing_m=spacing,
                    step_m=self.step_m,
                    obs_radius_m=self.obs_radius_m,
                )
            wp = self._lawnmower.next_waypoint(state, world, belief)
            dx = wp[0] - state.x
            dy = wp[1] - state.y
            d = float(np.hypot(dx, dy))
            if d > rem_cover + GEOM_EPS:
                ratio = rem_cover / d
                return world.clip_point(state.x + ratio * dx, state.y + ratio * dy)
            return wp

        if self._handoff_dist_m is None:
            self._handoff_dist_m = float(state.total_distance_m)
        return self._adapt.next_waypoint(state, world, belief)
