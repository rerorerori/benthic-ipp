"""Real-data verification tests for M7 (T7.1 real-data & T7.6 M5 bit-exactness).

Marked ``@pytest.mark.data`` (requires read-only access to main repo processed rasters
and M5 thesis_hybrid reference curve).

# docs/specs/07-feature-cover.md, Sec. 5
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from benthic.experiments.m5.models import make_model
from benthic.ipp.loop import run_mission
from benthic.ipp.strategies import Belief, ThesisHybridStrategy
from benthic.ipp.world import World

M7_CONFIG_PATH = Path("configs/m7.yaml")


class _ExplicitEntropyHybrid(ThesisHybridStrategy):
    def _cell_utility(self, state, world, belief: Belief) -> np.ndarray:
        del state, world
        return belief.entropy


def _load_m7_cfg_and_windows() -> tuple[dict, pd.DataFrame]:
    cfg = yaml.safe_load(M7_CONFIG_PATH.read_text(encoding="utf-8"))
    win_csv = Path(cfg["windows_csv"])
    if not win_csv.exists():
        pytest.skip(f"windows.csv not found at {win_csv}")
    return cfg, pd.read_csv(win_csv)


@pytest.mark.data
def test_t7_1_utility_entropy_bit_identical_real_hmb_p00() -> None:
    """T7.1 (real data): u=entropy generalized strategy matches thesis_hybrid on hmb_p00 B=1500."""
    cfg, wins = _load_m7_cfg_and_windows()
    row = wins[wins["window_id"] == "hmb_p00"].iloc[0]
    proc_dir = Path(cfg["processed_dir"])
    if not (proc_dir / str(row["block"])).exists():
        pytest.skip("Processed rasters not present.")

    torch.set_num_threads(2)
    world = World.from_rasters(
        proc_dir / str(row["block"]),
        window=(int(row["row0"]), int(row["col0"]), int(row["h"]), int(row["w"])),
        feature_bands=cfg["feature_bands"],
        n_classes=int(cfg["n_classes"]),
    )
    mcfg = cfg["mission"]
    seed = 0

    s_base = ThesisHybridStrategy(
        step_m=float(mcfg["step_m"]),
        n_candidates=int(mcfg["n_candidates"]),
        obs_radius_m=float(mcfg["obs_radius_m"]),
        replan_m=float(mcfg["replan_m"]),
        goal_block_m=float(mcfg["goal_block_m"]),
        goal_len_m=float(mcfg["goal_len_m"]),
        seed=seed,
    )
    s_gen = _ExplicitEntropyHybrid(
        step_m=float(mcfg["step_m"]),
        n_candidates=int(mcfg["n_candidates"]),
        obs_radius_m=float(mcfg["obs_radius_m"]),
        replan_m=float(mcfg["replan_m"]),
        goal_block_m=float(mcfg["goal_block_m"]),
        goal_len_m=float(mcfg["goal_len_m"]),
        seed=seed,
    )

    res_base = run_mission(
        world=world,
        strategy=s_base,
        model=make_model("gp", cfg["models"], seed=seed),
        budget_m=1500.0,
        init_transect_m=float(mcfg["init_transect_m"]),
        obs_radius_m=float(mcfg["obs_radius_m"]),
        refit_every_m=float(mcfg["refit_every_m"]),
        n_samples=int(mcfg["n_samples"]),
        batch_size=int(mcfg["batch_size"]),
        seed=seed,
        obs_flip_prob=float(mcfg["obs_flip_prob"]),
        ece_bins=int(cfg["ece_bins"]),
        exact_refit=True,
        plan_temperature=1.0,
    )
    res_gen = run_mission(
        world=world,
        strategy=s_gen,
        model=make_model("gp", cfg["models"], seed=seed),
        budget_m=1500.0,
        init_transect_m=float(mcfg["init_transect_m"]),
        obs_radius_m=float(mcfg["obs_radius_m"]),
        refit_every_m=float(mcfg["refit_every_m"]),
        n_samples=int(mcfg["n_samples"]),
        batch_size=int(mcfg["batch_size"]),
        seed=seed,
        obs_flip_prob=float(mcfg["obs_flip_prob"]),
        ece_bins=int(cfg["ece_bins"]),
        exact_refit=True,
        plan_temperature=1.0,
    )

    assert np.array_equal(res_gen.waypoints, res_base.waypoints)
    assert np.array_equal(res_gen.observed_mask, res_base.observed_mask)
    for col in res_base.curve.columns:
        assert np.array_equal(
            res_gen.curve[col].to_numpy(),
            res_base.curve[col].to_numpy(),
            equal_nan=True,
        ), f"Mismatch on column {col}"


@pytest.mark.data
def test_t7_6_thesis_hybrid_bit_identical_to_m5_hmb_e00() -> None:
    """T7.6: Current ThesisHybridStrategy reproduces M5 hmb_e00 s0 B=8000 bit-identically."""
    cfg, wins = _load_m7_cfg_and_windows()
    row = wins[wins["window_id"] == "hmb_e00"].iloc[0]
    proc_dir = Path(cfg["processed_dir"])
    ref_curve_path = (
        Path(cfg["m5_results_dir"])
        / "runs"
        / "gp"
        / str(row["block"])
        / "hmb_e00"
        / "thesis_hybrid_seed0"
        / "curve.csv"
    )
    if not ref_curve_path.exists():
        pytest.skip(f"M5 reference curve not found at {ref_curve_path}")

    torch.set_num_threads(2)
    world = World.from_rasters(
        proc_dir / str(row["block"]),
        window=(int(row["row0"]), int(row["col0"]), int(row["h"]), int(row["w"])),
        feature_bands=cfg["feature_bands"],
        n_classes=int(cfg["n_classes"]),
    )
    mcfg = cfg["mission"]
    seed = 0
    strat = ThesisHybridStrategy(
        step_m=float(mcfg["step_m"]),
        n_candidates=int(mcfg["n_candidates"]),
        obs_radius_m=float(mcfg["obs_radius_m"]),
        replan_m=float(mcfg["replan_m"]),
        goal_block_m=float(mcfg["goal_block_m"]),
        goal_len_m=float(mcfg["goal_len_m"]),
        seed=seed,
    )
    res = run_mission(
        world=world,
        strategy=strat,
        model=make_model("gp", cfg["models"], seed=seed),
        budget_m=8000.0,
        init_transect_m=float(mcfg["init_transect_m"]),
        obs_radius_m=float(mcfg["obs_radius_m"]),
        refit_every_m=float(mcfg["refit_every_m"]),
        n_samples=int(mcfg["n_samples"]),
        batch_size=int(mcfg["batch_size"]),
        seed=seed,
        obs_flip_prob=float(mcfg["obs_flip_prob"]),
        ece_bins=int(cfg["ece_bins"]),
        exact_refit=True,
        plan_temperature=1.0,
    )

    ref_df = pd.read_csv(ref_curve_path)
    assert len(res.curve) == len(ref_df)
    for col in ref_df.columns:
        assert np.array_equal(
            res.curve[col].to_numpy(),
            ref_df[col].to_numpy(),
            equal_nan=True,
        ), f"T7.6 bit-exact mismatch on M5 column {col}"
