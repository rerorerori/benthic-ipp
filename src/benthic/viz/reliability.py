"""Reliability diagram plotting for calibration inspection.

Reference:
    - Guo et al. (2017), "On Calibration of Modern Neural Networks", ICML.
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from benthic.models.metrics import DEFAULT_N_BINS, ece, reliability_curve

DEFAULT_FIGSIZE: tuple[float, float] = (5.5, 5.0)


def plot_reliability_diagram(
    probs: np.ndarray,
    y: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
    title: str | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Plot a reliability diagram with bin accuracy bars, diagonal, and ECE title.

    Pure plotting helper: returns a ``matplotlib.figure.Figure`` and does not
    write to disk.

    # Guo et al. 2017, Sec. 2
    """
    curve = reliability_curve(probs, y, n_bins=n_bins)
    ece_value = ece(probs, y, n_bins=n_bins)

    if ax is None:
        fig = Figure(figsize=DEFAULT_FIGSIZE)
        FigureCanvasAgg(fig)
        target_ax = fig.add_subplot(1, 1, 1)
    else:
        target_ax = ax
        parent_fig = target_ax.figure
        if not isinstance(parent_fig, Figure):
            raise TypeError("Provided Axes must belong to a matplotlib Figure.")
        fig = parent_fig

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_width = 1.0 / n_bins
    non_empty = curve.count > 0

    if np.any(non_empty):
        target_ax.bar(
            bin_edges[:-1][non_empty],
            curve.acc[non_empty],
            width=bin_width,
            align="edge",
            color="#3b82f6",
            edgecolor="#1e3a8a",
            alpha=0.8,
            label="Bin accuracy",
        )

    target_ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        color="#374151",
        linewidth=1.5,
        label="Perfect calibration",
    )

    heading = title if title is not None else "Reliability Diagram"
    target_ax.set_title(f"{heading} (ECE = {ece_value:.4f})")
    target_ax.set_xlabel("Confidence")
    target_ax.set_ylabel("Accuracy")
    target_ax.set_xlim(0.0, 1.0)
    target_ax.set_ylim(0.0, 1.0)
    target_ax.set_aspect("equal", adjustable="box")
    target_ax.grid(True, linestyle=":", alpha=0.5)
    target_ax.legend(loc="upper left")
    fig.tight_layout()

    return fig
