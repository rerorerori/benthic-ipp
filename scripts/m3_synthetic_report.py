"""Generate the M3 10-seed synthetic calibration table and reliability diagrams.

Usage (from repo root):
    uv run python scripts/m3_synthetic_report.py --config configs/models.yaml

Outputs (paths from config):
    - ``results/m3/synthetic_metrics.csv``: mean +/- std table across 10 seeds.
    - ``results/m3/synthetic_metrics_per_seed.csv``: per-seed metric rows.
    - ``results/figures/m3_reliability_synthetic.png``: reliability diagrams
      titled with "synthetic data".
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from benthic.common.config import add_config_args, load_config
from benthic.models.calibration import apply_temperature, fit_temperature
from benthic.models.ensemble import DeepEnsemble
from benthic.models.gp import SparseGPClassifier
from benthic.models.logistic import LogisticBaseline
from benthic.models.metrics import accuracy, brier, ece, macro_f1, nll
from benthic.models.synthetic import make_gaussian_classes
from benthic.viz.reliability import plot_reliability_diagram

_SEED_BASE: int = 10_000
_SEED_STRIDE: int = 3

MODEL_DISPLAY_ORDER: tuple[tuple[str, str], ...] = (
    ("bayes_optimal", "Bayes Optimal (Analytical)"),
    ("logistic", "Logistic Baseline"),
    ("logistic_temp_scaled", "Logistic + Temp Scaling"),
    ("ensemble", "Deep Ensemble"),
    ("ensemble_temp_scaled", "Deep Ensemble + Temp Scaling"),
    ("sparse_gp", "Sparse GP (SVGP)"),
)


def _evaluate_predictions(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    n_bins: int,
) -> dict[str, float]:
    """Compute all required M3 classification and calibration metrics."""
    return {
        "accuracy": accuracy(probs, y_true),
        "macro_f1": macro_f1(probs, y_true, K=n_classes),
        "nll": nll(probs, y_true),
        "brier": brier(probs, y_true),
        "ece": ece(probs, y_true, n_bins=n_bins),
    }


def run_report(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the 10-seed benchmark, save CSVs and reliability figure."""
    syn = cfg["synthetic"]
    d = int(syn["d"])
    n_classes = int(syn["n_classes"])
    sep = float(syn["sep"])
    n_train = int(syn["n_train"])
    n_val = int(syn["n_val"])
    n_test = int(syn["n_test"])
    n_bins = int(syn["n_bins"])
    seeds = [int(s) for s in syn["seeds"]]

    cal_cfg = cfg["calibration"]
    t_min = float(cal_cfg["t_min"])
    t_max = float(cal_cfg["t_max"])
    t_init = float(cal_cfg["t_init"])

    rows: list[dict[str, Any]] = []
    pooled_probs: dict[str, list[np.ndarray]] = {key: [] for key, _ in MODEL_DISPLAY_ORDER}
    pooled_y: list[np.ndarray] = []

    for seed in seeds:
        train_seed = _SEED_BASE + _SEED_STRIDE * seed
        val_seed = train_seed + 1
        test_seed = train_seed + 2

        X_train, y_train, _ = make_gaussian_classes(n_train, d, n_classes, sep, train_seed)
        X_val, y_val, _ = make_gaussian_classes(n_val, d, n_classes, sep, val_seed)
        X_test, y_test, p_bayes = make_gaussian_classes(n_test, d, n_classes, sep, test_seed)
        pooled_y.append(y_test)

        # 0. Analytical Bayes reference
        bayes_metrics = _evaluate_predictions(p_bayes, y_test, n_classes, n_bins)
        rows.append(
            {
                "seed": seed,
                "model": "bayes_optimal",
                **bayes_metrics,
                "temperature": float("nan"),
                "elapsed_sec": 0.0,
            }
        )
        pooled_probs["bayes_optimal"].append(p_bayes)

        # 1. LogisticBaseline + Temperature Scaling
        t0 = time.perf_counter()
        log_model = LogisticBaseline(n_classes=n_classes, seed=seed, **cfg["models"]["logistic"])
        log_model.fit(X_train, y_train)
        p_log = log_model.predict_proba(X_test)
        log_sec = time.perf_counter() - t0

        rows.append(
            {
                "seed": seed,
                "model": "logistic",
                **_evaluate_predictions(p_log, y_test, n_classes, n_bins),
                "temperature": float("nan"),
                "elapsed_sec": log_sec,
            }
        )
        pooled_probs["logistic"].append(p_log)

        t_log = fit_temperature(
            log_model.predict_logits(X_val),
            y_val,
            t_min=t_min,
            t_max=t_max,
            t_init=t_init,
        )
        p_log_cal = apply_temperature(log_model.predict_logits(X_test), t_log)
        rows.append(
            {
                "seed": seed,
                "model": "logistic_temp_scaled",
                **_evaluate_predictions(p_log_cal, y_test, n_classes, n_bins),
                "temperature": t_log,
                "elapsed_sec": log_sec,
            }
        )
        pooled_probs["logistic_temp_scaled"].append(p_log_cal)

        # 2. DeepEnsemble + Temperature Scaling
        t0 = time.perf_counter()
        ens_model = DeepEnsemble(n_classes=n_classes, seed=seed, **cfg["models"]["ensemble"])
        ens_model.fit(X_train, y_train)
        p_ens = ens_model.predict_proba(X_test)
        ens_sec = time.perf_counter() - t0

        rows.append(
            {
                "seed": seed,
                "model": "ensemble",
                **_evaluate_predictions(p_ens, y_test, n_classes, n_bins),
                "temperature": float("nan"),
                "elapsed_sec": ens_sec,
            }
        )
        pooled_probs["ensemble"].append(p_ens)

        t_ens = fit_temperature(
            ens_model.predict_logits(X_val),
            y_val,
            t_min=t_min,
            t_max=t_max,
            t_init=t_init,
        )
        p_ens_cal = apply_temperature(ens_model.predict_logits(X_test), t_ens)
        rows.append(
            {
                "seed": seed,
                "model": "ensemble_temp_scaled",
                **_evaluate_predictions(p_ens_cal, y_test, n_classes, n_bins),
                "temperature": t_ens,
                "elapsed_sec": ens_sec,
            }
        )
        pooled_probs["ensemble_temp_scaled"].append(p_ens_cal)

        # 3. SparseGPClassifier
        t0 = time.perf_counter()
        gp_model = SparseGPClassifier(n_classes=n_classes, seed=seed, **cfg["models"]["gp"])
        gp_model.fit(X_train, y_train)
        p_gp = gp_model.predict_proba(X_test)
        gp_sec = time.perf_counter() - t0

        rows.append(
            {
                "seed": seed,
                "model": "sparse_gp",
                **_evaluate_predictions(p_gp, y_test, n_classes, n_bins),
                "temperature": float("nan"),
                "elapsed_sec": gp_sec,
            }
        )
        pooled_probs["sparse_gp"].append(p_gp)

    per_seed_df = pd.DataFrame(rows)

    summary_rows: list[dict[str, Any]] = []
    metric_cols = ("accuracy", "macro_f1", "nll", "brier", "ece", "temperature", "elapsed_sec")
    for model_key, _ in MODEL_DISPLAY_ORDER:
        sub = per_seed_df[per_seed_df["model"] == model_key]
        entry: dict[str, Any] = {"model": model_key, "n_seeds": len(seeds)}
        for col in metric_cols:
            vals = sub[col].to_numpy(dtype=np.float64)
            if np.all(np.isnan(vals)):
                entry[f"{col}_mean"] = float("nan")
                entry[f"{col}_std"] = float("nan")
            else:
                entry[f"{col}_mean"] = float(np.mean(vals))
                entry[f"{col}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        summary_rows.append(entry)
    summary_df = pd.DataFrame(summary_rows)

    metrics_csv = Path(cfg["report"]["metrics_csv"])
    metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(metrics_csv, index=False)

    per_seed_csv = metrics_csv.with_name(f"{metrics_csv.stem}_per_seed.csv")
    per_seed_df.to_csv(per_seed_csv, index=False)

    # Reliability diagram grid (pooled across all 10 seeds)
    y_all = np.concatenate(pooled_y, axis=0)
    fig = Figure(figsize=(15.0, 9.5))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)

    for ax, (model_key, display_name) in zip(axes.flat, MODEL_DISPLAY_ORDER, strict=True):
        probs_all = np.concatenate(pooled_probs[model_key], axis=0)
        plot_reliability_diagram(
            probs_all,
            y_all,
            n_bins=n_bins,
            title=display_name,
            ax=ax,
        )

    fig.suptitle(
        f"M3 Calibration Reliability Diagrams — synthetic data "
        f"(d={d}, K={n_classes}, sep={sep}, {len(seeds)} seeds pooled, N={y_all.size})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    figure_path = Path(cfg["report"]["figure_path"])
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=150)

    return summary_df, per_seed_df


def _format_summary_table(summary_df: pd.DataFrame) -> str:
    """Format summary DataFrame as a readable Markdown table."""
    lines = [
        "| Model | Accuracy | Macro F1 | NLL | Brier | ECE | Temp (T) |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in summary_df.iterrows():
        temp_str = (
            "—"
            if np.isnan(row["temperature_mean"])
            else f"{row['temperature_mean']:.3f} ± {row['temperature_std']:.3f}"
        )
        lines.append(
            f"| `{row['model']}` "
            f"| {row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f} "
            f"| {row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} "
            f"| {row['nll_mean']:.4f} ± {row['nll_std']:.4f} "
            f"| {row['brier_mean']:.4f} ± {row['brier_std']:.4f} "
            f"| {row['ece_mean']:.4f} ± {row['ece_std']:.4f} "
            f"| {temp_str} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run M3 10-seed synthetic calibration benchmark and plot reliability diagrams."
    )
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    t0 = time.perf_counter()
    summary_df, _ = run_report(cfg)
    total_sec = time.perf_counter() - t0

    print(_format_summary_table(summary_df))
    print(f"\nSaved metrics: {cfg['report']['metrics_csv']}")
    print(f"Saved figure:  {cfg['report']['figure_path']}")
    print(f"Total runtime: {total_sec:.2f}s")


if __name__ == "__main__":
    main()
