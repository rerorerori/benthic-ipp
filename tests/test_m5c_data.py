"""Real-data bit-exact verification test T5c.4 for M5c default hooks (@pytest.mark.data).

# docs/specs/05c-ibv.md §2.2, §8 (T5c.4)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from benthic.common.config import load_config
from benthic.experiments.m5.models import make_model
from benthic.ipp.loop import run_mission, sample_initial_transect
from benthic.ipp.strategies import budget_matched_lane_spacing, make_strategy
from benthic.ipp.world import World

M5C_CONFIG_PATH = Path("configs/m5c.yaml")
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


def select_two_finished_gp_runs(
    m5_results_dir: Path,
    windows_df: pd.DataFrame,
) -> list[dict[str, object]]:
    """Select 1 finished bald_greedy and 1 finished lawnmower M5 GP run."""
    gp_root = m5_results_dir / "runs" / "gp"
    eval_wins = windows_df[windows_df["role"] == "eval"].reset_index(drop=True)
    chosen: list[dict[str, object]] = []

    for strat_name, subdir, budget_m in (
        ("bald_greedy", "bald_greedy_seed0", 8000.0),
        ("lawnmower", "lawnmower_B8000_seed0", 8000.0),
    ):
        found = None
        for wrow in eval_wins.itertuples(index=False):
            blk = str(wrow.block)
            wid = str(wrow.window_id)
            cpath = gp_root / blk / wid / subdir / "curve.csv"
            if cpath.is_file():
                found = {
                    "block": blk,
                    "window_id": wid,
                    "window": (int(wrow.row0), int(wrow.col0), int(wrow.h), int(wrow.w)),
                    "strategy": strat_name,
                    "budget_m": budget_m,
                    "seed": 0,
                    "m5_curve_path": cpath,
                }
                break
        if found is None:
            raise RuntimeError(f"No finished M5 GP run found for {strat_name!r} ({subdir}).")
        chosen.append(found)
    return chosen


@pytest.mark.data
def test_t5c_4_defaults_bit_exact_with_m5() -> None:
    """T5c.4: belief_hook=None and extras=None match 2 finished M5 GP runs bit-for-bit."""
    cfg = load_config(M5C_CONFIG_PATH)
    m5_dir = Path(cfg["m5_results_dir"])
    win_csv = Path(cfg["windows_csv"])
    proc_dir = Path(cfg["processed_dir"])
    if not win_csv.is_file() or not (m5_dir / "runs" / "gp").is_dir():
        pytest.skip("Finished M5 GP runs not available.")

    torch.set_num_threads(2)
    windows_df = pd.read_csv(win_csv)
    two_runs = select_two_finished_gp_runs(m5_dir, windows_df)
    assert len(two_runs) == 2

    mission_cfg = cfg["mission"]
    init_m = float(mission_cfg["init_transect_m"])
    obs_radius_m = float(mission_cfg["obs_radius_m"])
    lane_tol_m = float(mission_cfg.get("lane_spacing_tol_m", 1.0))
    out_root = Path(cfg["output_dir"]) / "t5c4_verify"

    for item in two_runs:
        blk = str(item["block"])
        strat_name = str(item["strategy"])
        budget_m = float(item["budget_m"])
        seed = int(item["seed"])
        window = item["window"]
        assert isinstance(window, tuple)

        world = World.from_rasters(
            proc_dir / blk,
            window=window,
            feature_bands=cfg["feature_bands"],
            n_classes=int(cfg["n_classes"]),
        )
        if strat_name == "lawnmower":
            _sxy, init_end = sample_initial_transect(world=world, init_transect_m=init_m, seed=seed)
            lane_spacing_m = budget_matched_lane_spacing(
                world=world,
                start_xy=init_end,
                remaining_m=budget_m - init_m,
                obs_radius_m=obs_radius_m,
                tol_m=lane_tol_m,
            )
        else:
            lane_spacing_m = 200.0

        strategy = make_strategy(
            strat_name,
            step_m=float(mission_cfg["step_m"]),
            n_candidates=int(mission_cfg["n_candidates"]),
            obs_radius_m=obs_radius_m,
            lane_spacing_m=lane_spacing_m,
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
            budget_m=budget_m,
            init_transect_m=init_m,
            obs_radius_m=obs_radius_m,
            refit_every_m=float(mission_cfg["refit_every_m"]),
            n_samples=int(mission_cfg["n_samples"]),
            batch_size=int(mission_cfg["batch_size"]),
            seed=seed,
            obs_flip_prob=float(mission_cfg["obs_flip_prob"]),
            ece_bins=int(cfg["ece_bins"]),
            exact_refit=True,
            belief_hook=None,
            output_dir=out_root,
            exp_name=f"{blk}_{item['window_id']}",
            overwrite=False,
        )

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
            f"[T5c.4 EXACT] {blk}/{item['window_id']}/{strat_name}_seed{seed} "
            f"rows={len(new_df)} final_nll={new_df.iloc[-1]['nll']:.6f} "
            f"elapsed={res.elapsed_s:.1f}s",
            flush=True,
        )


@pytest.mark.data
def test_t5c_9_ibv_greedy_real_data_bit_exact_with_pre_sapma(tmp_path: Path) -> None:
    """T5c.9 (real data): ibv_greedy with the SAPMA-1 code equals commit 3183b67 bit-for-bit.

    Two short missions (hmb_p00, hmb_p01; seed 0; B = 1500 m). The pre-change ``ibv.py`` is loaded
    from git; strategies/loop are unchanged on the ibv_greedy path (spec 05c, Sec. 11.6).
    """
    import importlib.util
    import subprocess

    from benthic.ipp.ibv import IBVBeliefHook

    cfg = load_config(M5C_CONFIG_PATH)
    win_csv = Path(cfg["windows_csv"])
    proc_dir = Path(cfg["processed_dir"])
    if not win_csv.is_file():
        pytest.skip("windows.csv not available.")
    try:
        src = subprocess.run(
            ["git", "show", "3183b67:src/benthic/ipp/ibv.py"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history with 3183b67 not available.")
    old_path = tmp_path / "ibv_old.py"
    old_path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("ibv_old_t5c9", old_path)
    assert spec is not None and spec.loader is not None
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)

    torch.set_num_threads(2)
    wins = pd.read_csv(win_csv)
    mc = cfg["mission"]
    ibv_cfg = cfg["ibv"]
    for wid in ("hmb_p00", "hmb_p01"):
        row = wins[wins["window_id"] == wid].iloc[0]
        world = World.from_rasters(
            proc_dir / str(row["block"]),
            window=(int(row["row0"]), int(row["col0"]), int(row["h"]), int(row["w"])),
            feature_bands=cfg["feature_bands"],
            n_classes=int(cfg["n_classes"]),
        )
        outs = []
        for hook_cls in (old.IBVBeliefHook, IBVBeliefHook):
            strategy = make_strategy(
                "ibv_greedy",
                step_m=float(mc["step_m"]),
                n_candidates=int(mc["n_candidates"]),
                obs_radius_m=float(mc["obs_radius_m"]),
                lane_spacing_m=200.0,
                replan_m=float(mc["replan_m"]),
                goal_block_m=float(mc["goal_block_m"]),
                goal_len_m=float(mc["goal_len_m"]),
                seed=0,
            )
            res = run_mission(
                world=world,
                strategy=strategy,
                model=make_model("gp", cfg["models"], seed=0),
                budget_m=1500.0,
                init_transect_m=float(mc["init_transect_m"]),
                obs_radius_m=float(mc["obs_radius_m"]),
                refit_every_m=float(mc["refit_every_m"]),
                n_samples=int(mc["n_samples"]),
                batch_size=int(mc["batch_size"]),
                seed=0,
                obs_flip_prob=float(mc["obs_flip_prob"]),
                ece_bins=int(cfg["ece_bins"]),
                exact_refit=True,
                belief_hook=hook_cls(
                    n_ref=int(ibv_cfg["n_ref"]),
                    tau_sq=1.0,
                    seed=0,
                    chunk_size=int(ibv_cfg["chunk_size"]),
                ),
            )
            outs.append(res)
        a, b = outs
        np.testing.assert_array_equal(a.waypoints, b.waypoints)
        np.testing.assert_array_equal(a.observed_mask, b.observed_mask)
        pd.testing.assert_frame_equal(a.curve, b.curve, check_exact=True)
