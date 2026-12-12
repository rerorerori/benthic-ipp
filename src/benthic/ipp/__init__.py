"""Informative Path Planning (IPP) simulation components (M4)."""

from __future__ import annotations

from benthic.ipp.loop import MissionResult, run_mission, sample_initial_transect
from benthic.ipp.reference_model import BootstrapLogistic
from benthic.ipp.strategies import (
    STRATEGY_NAMES,
    BALDGreedyStrategy,
    Belief,
    EntropyGreedyStrategy,
    LawnmowerStrategy,
    RandomStrategy,
    Strategy,
    ThesisHybridStrategy,
    build_belief_from_model,
    build_belief_from_probs,
    generate_candidates,
    make_strategy,
    segment_utility,
)
from benthic.ipp.vehicle import (
    BUDGET_EPS,
    GEOM_EPS,
    StepResult,
    VehicleState,
    make_initial_state,
    observed_cells_along_segment,
    step_vehicle,
)
from benthic.ipp.world import IGNORE_LABEL, World, make_synthetic_world

__all__ = [
    "BALDGreedyStrategy",
    "BUDGET_EPS",
    "Belief",
    "BootstrapLogistic",
    "EntropyGreedyStrategy",
    "GEOM_EPS",
    "IGNORE_LABEL",
    "LawnmowerStrategy",
    "MissionResult",
    "RandomStrategy",
    "STRATEGY_NAMES",
    "StepResult",
    "Strategy",
    "ThesisHybridStrategy",
    "VehicleState",
    "World",
    "build_belief_from_model",
    "build_belief_from_probs",
    "generate_candidates",
    "make_initial_state",
    "make_strategy",
    "make_synthetic_world",
    "observed_cells_along_segment",
    "run_mission",
    "sample_initial_transect",
    "segment_utility",
    "step_vehicle",
]
