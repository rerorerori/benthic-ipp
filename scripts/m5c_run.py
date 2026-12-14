"""M5c pilot + full run driver (docs/specs/05c-ibv.md Sec. 5, 6, 11; AG-12 run section).

Stages (each resumable; finished runs are skipped):
  1. wait   : optional, until M5b has ``--m5b-total`` curve.csv files (no heavy work alongside M5b).
  2. pilot  : ibv_greedy x tau^2 grid x 2 pilot windows x 3 seeds (Sec. 5)
              + ibv_v2 timing pilot (Sec. 11.4).
              tau^2 = argmin mean final NLL (tie -> 1.0). Writes results/m5c/pilot_summary.json.
  3. stop   : ibv_v2 estimated full time > 8 h -> STOP (AG-12).
              ibv_greedy estimate > 6 h -> n_ref 512 (Sec. 5, SAPMA).
  4. full   : {ibv_greedy, ibv_v2, bv_greedy} x 20 eval windows x 3 seeds, B = 8000.

Usage (repo root):
    uv run python scripts/m5c_run.py --config configs/m5c.yaml --wait-m5b
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from benthic.common.config import add_config_args, load_config
from benthic.experiments.m5c.runner import build_m5c_jobs, run_m5c_jobs_parallel

M5B_RUNS = Path("C:/Users/reror/Desktop/benthic/benthic-ipp-m5b/results/m5b/runs")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _wait_m5b(total: int, poll_s: int) -> None:
    while True:
        n = sum(1 for _ in M5B_RUNS.rglob("curve.csv")) if M5B_RUNS.exists() else 0
        if n >= total:
            _log(f"M5b complete ({n}/{total}); waiting 10 min for its analysis to start/settle.")
            time.sleep(600)
            return
        _log(f"M5b {n}/{total}; sleeping {poll_s}s")
        time.sleep(poll_s)


def _mean_elapsed(results: list[dict]) -> float:
    vals = [r["elapsed_s"] for r in results if not r["skipped"]]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="M5c pilot + full run")
    add_config_args(parser)
    parser.add_argument("--wait-m5b", action="store_true")
    parser.add_argument("--m5b-total", type=int, default=3120)
    parser.add_argument("--poll-s", type=int, default=300)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, overrides=args.overrides)
    n_workers = int(cfg["runtime"]["n_workers"])
    windows_df = pd.read_csv(cfg["windows_csv"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    if args.wait_m5b:
        _wait_m5b(args.m5b_total, args.poll_s)

    # ---- Pilot (Sec. 5 + Sec. 11.4) ----
    grid = [float(t) for t in cfg["pilot"]["tau_sq_grid"]]
    pilot_jobs = []
    for tau in grid:
        pilot_jobs += build_m5c_jobs(
            cfg,
            windows_df,
            window_role="pilot",
            tau_sq_override=tau,
            subdir_override=f"pilot/tau{tau:g}",
            strategies=("ibv_greedy",),
        )
    pilot_jobs += build_m5c_jobs(
        cfg,
        windows_df,
        window_role="pilot",
        subdir_override="pilot/v2",
        strategies=("ibv_v2",),
    )
    _log(f"Pilot: {len(pilot_jobs)} jobs, {n_workers} workers")
    t0 = time.perf_counter()
    pres = run_m5c_jobs_parallel(pilot_jobs, n_workers=n_workers)
    _log(f"Pilot wall {(time.perf_counter() - t0) / 60:.1f} min")

    df = pd.DataFrame(pres)
    means = df[df.strategy == "ibv_greedy"].groupby("tau_sq")["final_nll"].mean().to_dict()
    best = min(means.values())
    ties = [t for t, v in means.items() if abs(v - best) < 1e-12]
    tau_sel = 1.0 if 1.0 in ties else float(min(ties, key=lambda t: means[t]))

    # Elapsed per run from config snapshots (also valid when the pilot was resumed)
    def _elapsed(strategy: str, sub: str) -> float:
        vals = []
        for p in (out / sub).rglob("config.yaml"):
            import yaml

            snap = yaml.safe_load(p.read_text(encoding="utf-8"))
            if snap.get("strategy") == strategy:
                vals.append(float(snap["elapsed_s"]))
        return float(np.mean(vals)) if vals else float("nan")

    e_v1 = _elapsed("ibv_greedy", "pilot")
    e_v2 = _elapsed("ibv_v2", "pilot/v2")
    n_full_per_strat = 60
    est_v1_h = e_v1 * n_full_per_strat / n_workers / 3600
    est_v2_h = e_v2 * n_full_per_strat / n_workers / 3600
    est_total_h = (e_v1 + e_v2 + 0.5 * e_v1) * n_full_per_strat / n_workers / 3600
    summary = {
        "pilot_mean_final_nll_by_tau": {str(k): v for k, v in means.items()},
        "tau_sq_selected": tau_sel,
        "mean_elapsed_s": {"ibv_greedy": e_v1, "ibv_v2": e_v2},
        "est_full_h": {"ibv_greedy": est_v1_h, "ibv_v2": est_v2_h, "all_rough": est_total_h},
        "n_workers": n_workers,
    }
    n_ref = int(cfg["ibv"]["n_ref"])
    if est_v1_h > 6.0:
        n_ref = 512
        summary["sapma"] = "ibv_greedy estimate > 6 h -> n_ref 512 (Sec. 5)"
    stop = est_v2_h > 8.0
    summary["stop"] = bool(stop)
    summary["n_ref_full"] = n_ref
    (out / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log(f"Pilot summary: {json.dumps(summary)}")
    if stop:
        _log("STOP: ibv_v2 estimated full time > 8 h (AG-12). Open question for the user.")
        return
    if args.pilot_only:
        return

    # ---- Full run ----
    cfg["ibv"]["n_ref"] = n_ref
    jobs = build_m5c_jobs(
        cfg,
        windows_df,
        window_role="eval",
        tau_sq_override=tau_sel,
        strategies=("ibv_greedy", "ibv_v2", "bv_greedy"),
    )
    _log(f"Full: {len(jobs)} jobs, tau_sq={tau_sel}, n_ref={n_ref}, {n_workers} workers")
    t0 = time.perf_counter()
    fres = run_m5c_jobs_parallel(jobs, n_workers=n_workers)
    pd.DataFrame(fres).to_csv(out / "full_run_log.csv", index=False)
    _log(
        f"Full wall {(time.perf_counter() - t0) / 3600:.2f} h; "
        f"mean elapsed {_mean_elapsed(fres):.0f}s"
    )
    _log("DONE")


if __name__ == "__main__":
    main()
