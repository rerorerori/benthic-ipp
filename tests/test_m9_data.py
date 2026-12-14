"""Real-data verification test for M9 (T9.1: kappa=0 bit-identical to M5).

Marked ``@pytest.mark.data`` (requires read-only access to main repo processed rasters
and M5 reference curves).

# docs/specs/09-nav-drift.md, Sec. 5
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from benthic.experiments.m5.models import make_model
from benthic.ipp.drift import DriftModel
from benthic.ipp.loop import run_mission, sample_initial_transect
from benthic.ipp.strategies import (
    LawnmowerStrategy,
    ThesisHybridStrategy,
    budget_matched_lane_spacing,
)
from benthic.ipp.world import World

M9_CONFIG_PATH = Path("configs/m9.yaml")


@pytest.mark.data
def test_t9_1_kappa_zero_bit_identical_to_m5_hmb_e00() -> None:
    """T9.1: kappa=0 reproduces M5 lawnmower and thesis_hybrid (hmb_e00, s0, B=8000) bit-exact."""
    cfg = yaml.safe_load(M9_CONFIG_PATH.read_text(encoding="utf-8"))
    win_csv = Path(cfg["windows_csv"])
    if not win_csv.exists():
        pytest.skip(f"windows.csv not found at {win_csv}")
    wins = pd.read_csv(win_csv)
    row = wins[wins["window_id"] == "hmb_e00"].iloc[0]
    blk = str(row["block"])
    proc_dir = Path(cfg["processed_dir"])
    m5_dir = Path(cfg["m5_results_dir"]) / "runs" / "gp" / blk / "hmb_e00"
    lm_ref = m5_dir / "lawnmower_B8000_seed0" / "curve.csv"
    th_ref = m5_dir / "thesis_hybrid_seed0" / "curve.csv"
    if not (lm_ref.exists() and th_ref.exists()):
        pytest.skip("M5 reference curves not found.")

    torch.set_num_threads(2)
    world = World.from_rasters(
        proc_dir / blk,
        window=(int(row["row0"]), int(row["col0"]), int(row["h"]), int(row["w"])),
        feature_bands=cfg["feature_bands"],
        n_classes=int(cfg["n_classes"]),
    )
    mcfg = cfg["mission"]
    seed = 0

    # 1) Lawnmower B=8000 with kappa=0 DriftModel
    _st, init_end = sample_initial_transect(
        world, init_transect_m=float(mcfg["init_transect_m"]), seed=seed
    )
    spacing = budget_matched_lane_spacing(
        world=world,
        start_xy=init_end,
        remaining_m=8000.0 - float(mcfg["init_transect_m"]),
        obs_radius_m=float(mcfg["obs_radius_m"]),
        tol_m=float(mcfg["lane_spacing_tol_m"]),
    )
    res_lm = run_mission(
        world=world,
        strategy=LawnmowerStrategy(
            lane_spacing_m=spacing,
            step_m=float(mcfg["step_m"]),
            obs_radius_m=float(mcfg["obs_radius_m"]),
        ),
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
        drift_model=DriftModel(kappa=0.0, seed=seed),
    )
    ref_lm_df = pd.read_csv(lm_ref)
    for col in ref_lm_df.columns:
        assert np.array_equal(
            res_lm.curve[col].to_numpy(), ref_lm_df[col].to_numpy(), equal_nan=True
        ), f"T9.1 lawnmower mismatch on {col}"
    assert np.all(res_lm.curve["drift_m"].to_numpy() == 0.0)

    # 2) Thesis-Hybrid B=8000 with kappa=0 DriftModel
    res_th = run_mission(
        world=world,
        strategy=ThesisHybridStrategy(
            step_m=float(mcfg["step_m"]),
            n_candidates=int(mcfg["n_candidates"]),
            obs_radius_m=float(mcfg["obs_radius_m"]),
            replan_m=float(mcfg["replan_m"]),
            goal_block_m=float(mcfg["goal_block_m"]),
            goal_len_m=float(mcfg["goal_len_m"]),
            seed=seed,
        ),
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
        drift_model=DriftModel(kappa=0.0, seed=seed),
    )
    ref_th_df = pd.read_csv(th_ref)
    for col in ref_th_df.columns:
        assert np.array_equal(
            res_th.curve[col].to_numpy(), ref_th_df[col].to_numpy(), equal_nan=True
        ), f"T9.1 thesis_hybrid mismatch on {col}"
    assert np.all(res_th.curve["drift_m"].to_numpy() == 0.0)
