"""Real-data verification tests for M8 (T8.1-T8.4).

Marked ``@pytest.mark.data`` (run ONLY after M7 completes; no CPU sharing).

# docs/specs/08-learned-features.md, Sec. 5
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from benthic.experiments.m5.models import make_model
from benthic.ipp.feature_sets import load_world_for_feature_set
from benthic.ipp.loop import run_mission, sample_initial_transect
from benthic.ipp.strategies import (
    LawnmowerStrategy,
    ThesisHybridStrategy,
    budget_matched_lane_spacing,
)

M8_CONFIG_PATH = Path("configs/m8.yaml")


def _load_m8_cfg_and_windows() -> tuple[dict, pd.DataFrame]:
    cfg = yaml.safe_load(M8_CONFIG_PATH.read_text(encoding="utf-8"))
    win_csv = Path(cfg["windows_csv"])
    if not win_csv.exists():
        pytest.skip(f"windows.csv not found at {win_csv}")
    return cfg, pd.read_csv(win_csv)


@pytest.mark.data
def test_t8_1_t8_2_real_rasters_aligned_and_hz_bit_exact() -> None:
    """T8.1 & T8.2 on real HMB and Bodega Head windows."""
    cfg, wins = _load_m8_cfg_and_windows()
    proc_dir = Path(cfg["processed_dir"])
    for wid in ("hmb_e02", "bodega_e00"):
        row = wins[wins["window_id"] == wid].iloc[0]
        win = (int(row["row0"]), int(row["col0"]), int(row["h"]), int(row["w"]))
        w_h, _ = load_world_for_feature_set(
            proc_dir / str(row["block"]),
            feature_set="H",
            window=win,
            feature_bands=cfg["feature_bands"],
            n_classes=int(cfg["n_classes"]),
        )
        w_z, st_z = load_world_for_feature_set(
            proc_dir / str(row["block"]),
            feature_set="Z",
            window=win,
            feature_bands=cfg["feature_bands"],
            n_classes=int(cfg["n_classes"]),
        )
        w_hz, st_hz = load_world_for_feature_set(
            proc_dir / str(row["block"]),
            feature_set="HZ",
            window=win,
            feature_bands=cfg["feature_bands"],
            n_classes=int(cfg["n_classes"]),
        )
        assert w_z.n_features == 32
        assert w_hz.n_features == 49
        assert np.array_equal(w_hz.features[:, :, :17], w_h.features, equal_nan=True)
        assert np.array_equal(w_hz.valid, w_z.valid)
        assert st_z["n_dropped"] == st_hz["n_dropped"]


@pytest.mark.data
def test_t8_3_feature_set_h_bit_identical_to_m5_lawnmower_and_thesis() -> None:
    """T8.3: feature_set='H' reproduces M5 lawnmower (B=4000) and thesis_hybrid (B=8000)."""
    cfg, wins = _load_m8_cfg_and_windows()
    row = wins[wins["window_id"] == "hmb_e02"].iloc[0]
    blk = str(row["block"])
    win = (int(row["row0"]), int(row["col0"]), int(row["h"]), int(row["w"]))
    proc_dir = Path(cfg["processed_dir"])
    m5_runs = Path(cfg["m5_results_dir"]) / "runs" / "gp" / blk / "hmb_e02"
    lm_ref = m5_runs / "lawnmower_B4000_seed0" / "curve.csv"
    th_ref = m5_runs / "thesis_hybrid_seed0" / "curve.csv"
    if not (lm_ref.exists() and th_ref.exists()):
        pytest.skip("M5 reference curves not found.")

    torch.set_num_threads(2)
    world, _ = load_world_for_feature_set(
        proc_dir / blk,
        feature_set="H",
        window=win,
        feature_bands=cfg["feature_bands"],
        n_classes=int(cfg["n_classes"]),
    )
    mcfg = cfg["mission"]
    seed = 0

    # 1) Lawnmower B=4000
    _st, init_end = sample_initial_transect(
        world, init_transect_m=float(mcfg["init_transect_m"]), seed=seed
    )
    spacing = budget_matched_lane_spacing(
        world=world,
        start_xy=init_end,
        remaining_m=4000.0 - float(mcfg["init_transect_m"]),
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
        budget_m=4000.0,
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
    ref_lm_df = pd.read_csv(lm_ref)
    for col in ref_lm_df.columns:
        assert np.array_equal(
            res_lm.curve[col].to_numpy(), ref_lm_df[col].to_numpy(), equal_nan=True
        ), f"T8.3 lawnmower mismatch on {col}"

    # 2) Thesis-Hybrid B=8000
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
    )
    ref_th_df = pd.read_csv(th_ref)
    for col in ref_th_df.columns:
        assert np.array_equal(
            res_th.curve[col].to_numpy(), ref_th_df[col].to_numpy(), equal_nan=True
        ), f"T8.3 thesis_hybrid mismatch on {col}"
