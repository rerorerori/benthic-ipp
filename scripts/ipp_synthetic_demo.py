"""CLI entrypoint for the M4 synthetic world IPP demonstration (Spec 04, Sec. 8).

Usage (from repo root):
    uv run python scripts/ipp_synthetic_demo.py --config configs/ipp_synthetic.yaml
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.ipp.loop import run_mission
from benthic.ipp.reference_model import BootstrapLogistic
from benthic.ipp.strategies import make_strategy
from benthic.ipp.world import make_synthetic_world
from benthic.viz.ipp import plot_ipp_demo


def run_demo(config: dict[str, Any]) -> None:
    """Run 5 strategies x N seeds on a synthetic world and save the demo figure."""
    t_total_start = time.perf_counter()

    exp_cfg = config["experiment"]
    world_cfg = config["world"]
    veh_cfg = config["vehicle"]
    plan_cfg = config["planner"]
    model_cfg = config["model"]
    loop_cfg = config["loop"]

    world = make_synthetic_world(
        H=int(world_cfg["H"]),
        W=int(world_cfg["W"]),
        K=int(world_cfg["K"]),
        D=int(world_cfg["D"]),
        corr_len_m=float(world_cfg["corr_len_m"]),
        class_props=[float(p) for p in world_cfg["class_props"]],
        feature_noise=float(world_cfg["feature_noise"]),
        cell_m=float(world_cfg["cell_m"]),
        seed=int(world_cfg["world_seed"]),
    )

    seeds: list[int] = [int(s) for s in exp_cfg["seeds"]]
    strategies: list[str] = [str(s) for s in exp_cfg["strategies"]]
    first_seed = seeds[0]

    trajectories_seed0: dict[str, np.ndarray] = {}
    curves_by_strategy: dict[str, list[pd.DataFrame]] = {s: [] for s in strategies}
    durations_by_strategy: dict[str, list[float]] = {s: [] for s in strategies}
    refits_by_strategy: dict[str, list[int]] = {s: [] for s in strategies}

    for strat_name in strategies:
        for seed in seeds:
            strategy = make_strategy(
                strat_name,
                step_m=float(plan_cfg["step_m"]),
                n_candidates=int(plan_cfg["n_candidates"]),
                obs_radius_m=float(veh_cfg["obs_radius_m"]),
                lane_spacing_m=float(plan_cfg["lane_spacing_m"]),
                replan_m=float(plan_cfg["replan_m"]),
                goal_block_m=float(plan_cfg["goal_block_m"]),
                goal_len_m=float(plan_cfg["goal_len_m"]),
                seed=seed,
                progress_weight=float(plan_cfg["thesis_progress_weight"]),
                entropy_weight=float(plan_cfg["thesis_entropy_weight"]),
            )
            model = BootstrapLogistic(
                n_classes=world.n_classes,
                n_members=int(model_cfg["n_members"]),
                c_reg=float(model_cfg["c_reg"]),
                max_iter=int(model_cfg["max_iter"]),
                seed=seed,
            )
            result = run_mission(
                world=world,
                strategy=strategy,
                model=model,
                budget_m=float(veh_cfg["budget_m"]),
                init_transect_m=float(veh_cfg["init_transect_m"]),
                obs_radius_m=float(veh_cfg["obs_radius_m"]),
                refit_every_m=float(loop_cfg["refit_every_m"]),
                n_samples=int(model_cfg["n_samples"]),
                batch_size=int(model_cfg["batch_size"]),
                seed=seed,
                obs_flip_prob=float(veh_cfg["obs_flip_prob"]),
                ece_bins=int(loop_cfg["ece_bins"]),
                output_dir=Path(exp_cfg["output_dir"]),
                exp_name=str(exp_cfg["name"]),
                config_snapshot=config,
                overwrite=bool(loop_cfg["overwrite"]),
            )
            curves_by_strategy[strat_name].append(result.curve)
            durations_by_strategy[strat_name].append(result.elapsed_s)
            refits_by_strategy[strat_name].append(result.n_refits)
            if seed == first_seed:
                trajectories_seed0[strat_name] = result.waypoints

    fig_path = Path(exp_cfg["figure_path"])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_ipp_demo(
        world=world,
        trajectories_seed0=trajectories_seed0,
        curves_by_strategy=curves_by_strategy,
        title=(
            f"M4 IPP Demo — synthetic world "
            f"({world.height}x{world.width}, cell={world.cell_m:g} m, "
            f"budget={float(veh_cfg['budget_m']):g} m, {len(seeds)} seeds)"
        ),
    )
    fig.savefig(fig_path, dpi=150)

    total_s = time.perf_counter() - t_total_start
    print(f"Saved demo figure to {fig_path} (total wall time: {total_s:.2f}s)")
    print("Per-strategy summary (descriptive only; no statistical claims in M4):")
    for strat_name in strategies:
        mean_t = float(np.mean(durations_by_strategy[strat_name]))
        mean_refits = float(np.mean(refits_by_strategy[strat_name]))
        final_accs = [float(df["acc_unobs"].iloc[-1]) for df in curves_by_strategy[strat_name]]
        final_nlls = [float(df["nll_unobs"].iloc[-1]) for df in curves_by_strategy[strat_name]]
        print(
            f"  {strat_name:15s} | mean_time={mean_t:.3f}s | mean_refits={mean_refits:.1f} "
            f"| final_acc_unobs={np.mean(final_accs):.3f}±{np.std(final_accs):.3f} "
            f"| final_nll_unobs={np.mean(final_nlls):.3f}±{np.std(final_nlls):.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M4 synthetic world IPP demonstration.")
    add_config_args(parser)
    args = parser.parse_args()
    config = load_config(args.config, overrides=args.overrides)
    run_demo(config)


if __name__ == "__main__":
    main()
