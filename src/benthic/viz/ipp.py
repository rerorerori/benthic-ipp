"""Visualization helpers for IPP synthetic world demonstrations (M4).

Pure plotting helper: builds and returns a :class:`matplotlib.figure.Figure` without
calling ``pyplot.show()`` or writing to disk directly.

# Spec 04, Sec. 8
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from benthic.ipp.world import World

DEFAULT_DEMO_FIGSIZE: tuple[float, float] = (14.5, 5.4)
INTERP_GRID_POINTS: int = 80

STRATEGY_COLORS: dict[str, str] = {
    "lawnmower": "#1f2937",
    "random": "#9ca3af",
    "entropy_greedy": "#2563eb",
    "bald_greedy": "#dc2626",
    "thesis_hybrid": "#059669",
}

STRATEGY_LABELS: dict[str, str] = {
    "lawnmower": "Lawnmower",
    "random": "Random",
    "entropy_greedy": "Entropy Greedy",
    "bald_greedy": "BALD Greedy",
    "thesis_hybrid": "Thesis Hybrid",
}

HABITAT_PALETTE: tuple[str, ...] = (
    "#e5d8bd",  # class 0: soft sediment
    "#a6bddb",  # class 1: mixed substrate
    "#756bb1",  # class 2: hard rock
    "#fdae6b",  # class 3 (if K >= 4)
    "#74c476",  # class 4 (if K >= 5)
)


def _aggregate_curves(
    curves: Sequence[pd.DataFrame],
    metric_col: str,
    dist_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate per-seed metric curves onto ``dist_grid`` and compute mean and std."""
    values = np.empty((len(curves), dist_grid.size), dtype=np.float64)
    for i, df in enumerate(curves):
        x = df["dist_m"].to_numpy(dtype=np.float64)
        y = df[metric_col].to_numpy(dtype=np.float64)
        values[i] = np.interp(dist_grid, x, y)
    mean = np.mean(values, axis=0)
    std = np.std(values, axis=0, ddof=0)
    return mean, std


def plot_ipp_demo(
    world: World,
    trajectories_seed0: Mapping[str, np.ndarray],
    curves_by_strategy: Mapping[str, Sequence[pd.DataFrame]],
    *,
    acc_col: str = "acc_unobs",
    nll_col: str = "nll_unobs",
    title: str = "M4 IPP Demo (synthetic world)",
    figsize: tuple[float, float] = DEFAULT_DEMO_FIGSIZE,
) -> Figure:
    """Create the 3-panel M4 synthetic world demonstration figure.

    Panels:
        (a) Ground-truth habitat map with seed-0 AUV trajectories for all strategies.
        (b) Accuracy vs. distance traveled (mean ± std across seeds).
        (c) NLL vs. distance traveled (mean ± std across seeds).
    """
    if "synthetic world" not in title.lower():
        raise ValueError(
            f"Demo figure title must contain 'synthetic world' per Spec 04 Sec. 8, got {title!r}."
        )

    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    ax_map, ax_acc, ax_nll = axes[0], axes[1], axes[2]

    # Panel (a): ground-truth map + trajectories for seed 0
    cmap = ListedColormap(HABITAT_PALETTE[: world.n_classes])
    ax_map.imshow(
        world.labels,
        cmap=cmap,
        vmin=-0.5,
        vmax=world.n_classes - 0.5,
        origin="upper",
        extent=(0.0, world.width_m, world.height_m, 0.0),
        alpha=0.85,
    )
    for strat_name, waypoints in trajectories_seed0.items():
        if waypoints.size == 0:
            continue
        color = STRATEGY_COLORS.get(strat_name, "#111827")
        label = STRATEGY_LABELS.get(strat_name, strat_name)
        ax_map.plot(
            waypoints[:, 0],
            waypoints[:, 1],
            color=color,
            linewidth=1.5,
            alpha=0.9,
            label=label,
        )
        ax_map.scatter(
            [waypoints[0, 0]],
            [waypoints[0, 1]],
            color="#000000",
            s=28,
            zorder=5,
        )
    ax_map.set_title("(a) Ground-truth habitats & paths (seed 0)")
    ax_map.set_xlabel("x (m)")
    ax_map.set_ylabel("y (m)")
    ax_map.set_xlim(0.0, world.width_m)
    ax_map.set_ylim(world.height_m, 0.0)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.legend(loc="lower right", fontsize=8, framealpha=0.9)

    # Common distance axis across all runs
    min_d = max(
        float(df["dist_m"].iloc[0])
        for curves in curves_by_strategy.values()
        for df in curves
    )
    max_d = min(
        float(df["dist_m"].iloc[-1])
        for curves in curves_by_strategy.values()
        for df in curves
    )
    dist_grid = np.linspace(min_d, max_d, INTERP_GRID_POINTS)

    # Panel (b) & (c): Accuracy and NLL vs distance (mean +/- std)
    for strat_name, curves in curves_by_strategy.items():
        color = STRATEGY_COLORS.get(strat_name, "#111827")
        label = STRATEGY_LABELS.get(strat_name, strat_name)

        acc_mean, acc_std = _aggregate_curves(curves, acc_col, dist_grid)
        ax_acc.plot(dist_grid, acc_mean, color=color, linewidth=1.8, label=label)
        ax_acc.fill_between(
            dist_grid,
            acc_mean - acc_std,
            acc_mean + acc_std,
            color=color,
            alpha=0.16,
        )

        nll_mean, nll_std = _aggregate_curves(curves, nll_col, dist_grid)
        ax_nll.plot(dist_grid, nll_mean, color=color, linewidth=1.8, label=label)
        ax_nll.fill_between(
            dist_grid,
            nll_mean - nll_std,
            nll_mean + nll_std,
            color=color,
            alpha=0.16,
        )

    ax_acc.set_title("(b) Accuracy on unobserved cells (mean ± std)")
    ax_acc.set_xlabel("Distance traveled (m)")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.0)
    ax_acc.grid(True, linestyle=":", alpha=0.5)
    ax_acc.legend(loc="lower right", fontsize=8)

    ax_nll.set_title("(c) NLL on unobserved cells (mean ± std)")
    ax_nll.set_xlabel("Distance traveled (m)")
    ax_nll.set_ylabel("NLL (nats)")
    ax_nll.grid(True, linestyle=":", alpha=0.5)
    ax_nll.legend(loc="upper right", fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig
