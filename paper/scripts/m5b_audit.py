"""Independent audit of the pre-registered M5b families (spec 05b, Sec. 8).

Recomputes Family A and Family B directly from the raw ``curve.csv`` files of M5
(T1 baseline) and M5b, without importing the M5b analysis code:

- Family A: nll_recon(T05) - nll(T1) and nll_recon(T2) - nll(T1);
  3 adaptive strategies x 3 budgets x 2 contrasts = 18 tests, Holm.
- Family B: CV - T1 with (a) nll_cal(CV) vs nll(T1) and (b) nll_recon(CV) vs nll(T1);
  3 x 3 x 2 = 18 tests, Holm.
Regions pooled (n = 20 windows), seed means first, exact two-sided Wilcoxon
(zero_method="zsplit"), median difference, window bootstrap 95% CI of the median (spec 05b Sec. 8; effect size = median)
(10 000 resamples, seed 42), practical equivalence band +-0.01 nat.

Also checks the stop rule: the lawnmower's nll_recon must not change across
temperature conditions (compared with M5's lawnmower ``nll``).

Usage:
    python m5b_audit.py <m5_results_dir> <m5b_results_dir> [--partial] [--ref stats.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BLOCKS = ["offshore_half_moon_bay", "offshore_bodega_head"]
STRATEGIES = ["entropy_greedy", "bald_greedy", "thesis_hybrid"]
BUDGETS = [4000, 5500, 8000]
SEEDS = [0, 1, 2]
EQ_BAND = 0.01


def at_dist(path: Path, dist: float, col: str) -> float:
    c = pd.read_csv(path)
    r = c[np.isclose(c.dist_m, dist, atol=1e-6)]
    if len(r) != 1:
        raise ValueError(f"{path}: {len(r)} rows at dist {dist}")
    return float(r[col].iloc[0])


def m5_path(m5: Path, blk: str, w: str, strat: str, b: int, s: int) -> Path:
    base = m5 / "runs" / "gp" / blk / w
    if strat == "lawnmower":
        return base / f"lawnmower_B{b}_seed{s}" / "curve.csv"
    return base / f"{strat}_seed{s}" / "curve.csv"


def m5b_path(m5b: Path, cond: str, blk: str, w: str, strat: str, b: int, s: int) -> Path:
    bb = b if strat == "lawnmower" else max(BUDGETS)
    return m5b / "runs" / cond / "gp" / blk / w / strat / f"b{bb}" / f"s{s}" / "curve.csv"


def eval_windows(m5: Path) -> list[tuple[str, str]]:
    win = pd.read_csv(m5 / "windows.csv")
    win = win[(win.role == "eval") & (win.block.isin(BLOCKS))]
    return [(r.block, r.window_id) for r in win.itertuples()]


def seed_mean(paths: list[Path], dist: float, col: str, partial: bool) -> float:
    vals = []
    for p in paths:
        if not p.exists():
            if partial:
                continue
            raise FileNotFoundError(p)
        vals.append(at_dist(p, dist, col))
    return float(np.mean(vals)) if vals else np.nan


def bootstrap_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = np.median(x[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def family(diffs: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in diffs.groupby(keys):
        x = g["diff"].dropna().to_numpy()
        if len(x) < 2:
            continue
        p = wilcoxon(x, zero_method="zsplit", alternative="two-sided", method="exact").pvalue
        lo, hi = bootstrap_ci(x)
        rec = dict(zip(keys, key if isinstance(key, tuple) else (key,), strict=True))
        rec.update(
            n=len(x),
            median_diff=float(np.median(x)),
            mean_diff=float(np.mean(x)),
            ci95_lo=lo,
            ci95_hi=hi,
            n_neg=int((x < 0).sum()),
            p=float(p),
            equivalent=bool(-EQ_BAND < lo and hi < EQ_BAND),
        )
        for blk in BLOCKS:
            xb = g.loc[g.block == blk, "diff"].dropna()
            rec[f"median_{blk.replace('offshore_', '')[:4]}"] = (
                float(np.median(xb)) if len(xb) else np.nan
            )
        rows.append(rec)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p.to_numpy())
    out["significant"] = out.p_holm < 0.05
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("m5", type=Path)
    ap.add_argument("m5b", type=Path)
    ap.add_argument("--partial", action="store_true", help="use whatever seeds/windows exist")
    ap.add_argument("--ref", type=Path, help="AG stats csv to compare against (optional)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    wins = eval_windows(a.m5)
    rows_a, rows_b, rows_or, lm_check = [], [], [], []
    for blk, w in wins:
        for b in BUDGETS:
            for st in STRATEGIES:
                t1 = seed_mean([m5_path(a.m5, blk, w, st, b, s) for s in SEEDS], b, "nll", False)
                for cond in ["T05", "T2"]:
                    v = seed_mean(
                        [m5b_path(a.m5b, cond, blk, w, st, b, s) for s in SEEDS],
                        b,
                        "nll_recon",
                        a.partial,
                    )
                    rows_a.append((f"{cond}-T1", st, b, blk, w, v - t1))
                cv_paths = [m5b_path(a.m5b, "CV", blk, w, st, b, s) for s in SEEDS]
                rows_b.append(
                    ("cal_map", st, b, blk, w, seed_mean(cv_paths, b, "nll_cal", a.partial) - t1)
                )
                rows_b.append(
                    ("steering", st, b, blk, w, seed_mean(cv_paths, b, "nll_recon", a.partial) - t1)
                )
                or_paths = [m5b_path(a.m5b, "OR", blk, w, st, b, s) for s in SEEDS]
                v_or = seed_mean(or_paths, b, "nll_recon", a.partial)
                rows_or.append(("OR-T1 steering", st, b, blk, w, v_or - t1))
                rows_or.append(("OR-CV steering", st, b, blk, w,
                                v_or - seed_mean(cv_paths, b, "nll_recon", a.partial)))
                rows_or.append(("OR map(T_or)-T1", st, b, blk, w,
                                seed_mean(or_paths, b, "nll_plan", a.partial) - t1))
            for cond in ["T05", "T2", "CV", "OR"]:
                for s in SEEDS:
                    p = m5b_path(a.m5b, cond, blk, w, "lawnmower", b, s)
                    if p.exists():
                        ref = at_dist(m5_path(a.m5, blk, w, "lawnmower", b, s), b, "nll")
                        lm_check.append(abs(at_dist(p, b, "nll_recon") - ref))

    cols = ["contrast", "strategy", "budget_m", "block", "window", "diff"]
    da, db = pd.DataFrame(rows_a, columns=cols), pd.DataFrame(rows_b, columns=cols)
    dor = pd.DataFrame(rows_or, columns=cols)
    keys = ["contrast", "strategy", "budget_m"]
    print(
        f"windows {len(wins)}  family A cells with data {da['diff'].notna().sum()}/{len(da)}"
        f"  family B {db['diff'].notna().sum()}/{len(db)}"
    )
    if lm_check:
        print(
            f"lawnmower invariance: {len(lm_check)} runs, max |dNLL vs M5| = {max(lm_check):.3g}"
            + ("  ** STOP RULE VIOLATED **" if max(lm_check) > 1e-9 else "  OK")
        )

    pd.set_option("display.width", 220)
    results = {}
    for name, d in [("A", da), ("B", db), ("OR (secondary, exploratory; Holm over all OR tests)", dor)]:
        if d["diff"].notna().sum() == 0:
            print(f"Family {name}: no data yet")
            continue
        f = family(d, keys)
        results[name] = f
        print(f"\nFamily {name} ({len(f)} tests)")
        print(f.drop(columns=["p"]).round(4).to_string(index=False))

    if a.ref is not None and results:
        ref = pd.read_csv(a.ref)
        print(f"\nReference file {a.ref} columns: {list(ref.columns)}")
        print("Compare manually or adapt the merge keys to these columns.")
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([f.assign(family=k) for k, f in results.items()]).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
