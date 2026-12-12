"""Real-data bit-exact verification test T5b.1 for M5 GP run reuse (@pytest.mark.data).

# docs/specs/05b-calibration.md §6, §9 (T5b.1)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from benthic.common.config import load_config
from benthic.experiments.m5.models import make_model
from benthic.ipp.loop import run_mission
from benthic.ipp.strategies import make_strategy
from benthic.ipp.world import World

M5B_CONFIG_PATH = Path("configs/m5b.yaml")
ADAPTIVE_THREE: tuple[str, ...] = ("entropy_greedy", "bald_greedy", "thesis_hybrid")
M5_COMPARE_COLS: tuple[str, ...] = (
    "dist_m",
    "n_obs",
    "acc",
    "macro_f1",
    "nll",
    "brier",
    "ece",
    "acc_unobs",
    "nll_unobs",
    "macro_f1_unobs",
    "brier_unobs",
    "ece_unobs",
    "obs_class_0",
    "obs_class_1",
    "obs_class_2",
)


def select_six_finished_gp_runs(
    m5_results_dir: Path,
    windows_df: pd.DataFrame,
) -> list[dict[str, object]]:
    """Select 2 finished GP runs per adaptive strategy (3 x 2 = 6), preferring distinct blocks."""
    gp_root = m5_results_dir / "runs" / "gp"
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    selected: list[dict[str, object]] = []

    for strat in ADAPTIVE_THREE:
        hmb_cands: list[dict[str, object]] = []
        bod_cands: list[dict[str, object]] = []
        for wrow in eval_wins.itertuples(index=False):
            blk = str(wrow.block)
            wid = str(wrow.window_id)
            cpath = gp_root / blk / wid / f"{strat}_seed0" / "curve.csv"
            if not cpath.is_file():
                continue
            item = {
                "block": blk,
                "window_id": wid,
                "window": (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w)),
                "strategy": strat,
                "seed": 0,
                "m5_curve_path": cpath,
            }
            if "bodega" in blk:
                bod_cands.append(item)
            else:
                hmb_cands.append(item)

        if hmb_cands and bod_cands:
            selected.extend([hmb_cands[0], bod_cands[0]])
        elif len(hmb_cands) >= 2:
            selected.extend(hmb_cands[:2])
        elif len(bod_cands) >= 2:
            selected.extend(bod_cands[:2])
        else:
            raise RuntimeError(f"Fewer than 2 finished M5 GP runs found for strategy {strat!r}.")
    return selected


@pytest.mark.data
def test_t5b_1_m5_gp_bit_exact_reuse() -> None:
    """T5b.1: Re-running 6 finished M5 GP runs at T=1 matches M5 curve.csv bit-for-bit."""
    cfg = load_config(M5B_CONFIG_PATH)
    m5_dir = Path(cfg["m5_results_dir"])
    win_csv = Path(cfg["windows_csv"])
    proc_dir = Path(cfg["processed_dir"])
    if not win_csv.is_file() or not (m5_dir / "runs" / "gp").is_dir():
        pytest.skip("Finished M5 GP runs not available.")

    torch.set_num_threads(2)
    windows_df = pd.read_csv(win_csv)
    six_runs = select_six_finished_gp_runs(m5_dir, windows_df)
    assert len(six_runs) == 6

    mission_cfg = cfg["mission"]
    b_max = max(float(b) for b in cfg["budgets_m"])
    out_root = Path(cfg["output_dir"]) / "t5b1_verify"

    for item in six_runs:
        blk = str(item["block"])
        strat_name = str(item["strategy"])
        seed = int(item["seed"])
        window = item["window"]
        assert isinstance(window, tuple)

        world = World.from_rasters(
            proc_dir / blk,
            window=window,
            feature_bands=cfg["feature_bands"],
            n_classes=int(cfg["n_classes"]),
        )
        strategy = make_strategy(
            strat_name,
            step_m=float(mission_cfg["step_m"]),
            n_candidates=int(mission_cfg["n_candidates"]),
            obs_radius_m=float(mission_cfg["obs_radius_m"]),
            lane_spacing_m=200.0,
            replan_m=float(mission_cfg["replan_m"]),
            goal_block_m=float(mission_cfg["goal_block_m"]),
            goal_len_m=float(mission_cfg["goal_len_m"]),
            seed=seed,
        )
        model = make_model("gp", cfg["models"], seed=seed)
        res = run_mission(
            world=world,
            strategy=strategy,
            model=model,
            budget_m=b_max,
            init_transect_m=float(mission_cfg["init_transect_m"]),
            obs_radius_m=float(mission_cfg["obs_radius_m"]),
            refit_every_m=float(mission_cfg["refit_every_m"]),
            n_samples=int(mission_cfg["n_samples"]),
            batch_size=int(mission_cfg["batch_size"]),
            seed=seed,
            obs_flip_prob=float(mission_cfg["obs_flip_prob"]),
            ece_bins=int(cfg["ece_bins"]),
            plan_temperature=1.0,
            exact_refit=True,
            output_dir=out_root,
            exp_name=f"{blk}_{item['window_id']}",
            overwrite=False,
        )

        # Compare CSV-serialized arrays bit-for-bit on all M5 columns
        assert res.run_dir is not None
        new_df = pd.read_csv(res.run_dir / "curve.csv")
        m5_df = pd.read_csv(Path(str(item["m5_curve_path"])))
        assert len(new_df) == len(m5_df)
        for col in M5_COMPARE_COLS:
            np.testing.assert_array_equal(
                new_df[col].to_numpy(),
                m5_df[col].to_numpy(),
                err_msg=f"Bit mismatch in {item['window_id']} {strat_name} column {col}",
            )
        print(
            f"[T5b.1 EXACT] {blk}/{item['window_id']}/{strat_name}_seed{seed} "
            f"rows={len(new_df)} final_nll={new_df.iloc[-1]['nll']:.6f} "
            f"elapsed={res.elapsed_s:.1f}s",
            flush=True,
        )
