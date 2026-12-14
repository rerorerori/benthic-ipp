"""Independent M6 analysis (spec 06-rollout §6), written before any M6 data existed.

Family R  (primary, 6 tests, Holm): rollout_hybrid - {thesis_hybrid, lawnmower} x B.
Family R' (exploratory, 6 tests, Holm separate):
    rollout_hybrid - rollout_hybrid_d1, rollout_hybrid_d1 - thesis_hybrid, x B.
Descriptive: rollout_hybrid_lab - rollout_hybrid, per-region medians, acc/ece medians.

Window = analysis unit (seed mean first), regions pooled (n = 20), exact two-sided
Wilcoxon (zsplit), median difference, window bootstrap 95% CI of the median
(10 000 resamples, seed 42), equivalence band +-0.01 nat.

Usage: python -I m6_analysis.py <m5_root> <m6_root> <out_dir> [--allow-missing-lab]
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

B = [4000, 5500, 8000]
BLOCKS = ["offshore_half_moon_bay", "offshore_bodega_head"]
SEEDS = range(3)
ROLL = ["rollout_hybrid", "rollout_hybrid_d1", "rollout_hybrid_lab"]
METRICS = ["nll", "acc", "ece"]


def at(path, b, col):
    c = pd.read_csv(path)
    r = c[np.isclose(c.dist_m, b, atol=1e-6)]
    assert len(r) == 1, (path, b, len(r))
    return float(r[col].iloc[0])


def seed_mean(paths, b, col):
    return float(np.mean([at(p, b, col) for p in paths]))


def collect(m5, m6, allow_missing_lab):
    rows = []
    for blk in BLOCKS:
        wdirs = sorted(glob.glob(f"{m5}/runs/gp/{blk}/*_e*"))
        assert len(wdirs) == 10, (blk, len(wdirs))
        for wdir in wdirs:
            w = os.path.basename(wdir)
            for b in B:
                rec = {"block": blk, "w": w, "b": b}
                for col in METRICS:
                    rec[f"lawnmower:{col}"] = seed_mean(
                        [f"{wdir}/lawnmower_B{b}_seed{s}/curve.csv" for s in SEEDS], b, col
                    )
                    rec[f"thesis_hybrid:{col}"] = seed_mean(
                        [f"{wdir}/thesis_hybrid_seed{s}/curve.csv" for s in SEEDS], b, col
                    )
                    for st in ROLL:
                        ps = [f"{m6}/runs/gp/{blk}/{w}/{st}/b8000/s{s}/curve.csv" for s in SEEDS]
                        if (
                            st == "rollout_hybrid_lab"
                            and allow_missing_lab
                            and not all(os.path.exists(p) for p in ps)
                        ):
                            rec[f"{st}:{col}"] = np.nan
                            continue
                        rec[f"{st}:{col}"] = seed_mean(ps, b, col)
                rows.append(rec)
    d = pd.DataFrame(rows)
    assert d.groupby("b").size().eq(20).all()
    return d


def boot_median_ci(x, rng, n=10_000):
    idx = rng.integers(0, len(x), size=(n, len(x)))
    meds = np.median(x[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def family(d, name, pairs, seed=42):
    rng = np.random.default_rng(seed)
    res = []
    for a, c in pairs:
        for b in B:
            g = d[d.b == b]
            x = (g[f"{a}:nll"] - g[f"{c}:nll"]).to_numpy()
            p = wilcoxon(x, zero_method="zsplit", alternative="two-sided", method="exact").pvalue
            lo, hi = boot_median_ci(x, rng)
            hm = g[g.block == BLOCKS[0]]
            bd = g[g.block == BLOCKS[1]]
            res.append(
                dict(
                    family=name,
                    a=a,
                    ref=c,
                    budget=b,
                    n=len(x),
                    median=float(np.median(x)),
                    ci_lo=lo,
                    ci_hi=hi,
                    n_neg=int((x < 0).sum()),
                    p=float(p),
                    median_hmb=float(np.median(hm[f"{a}:nll"] - hm[f"{c}:nll"])),
                    median_bodega=float(np.median(bd[f"{a}:nll"] - bd[f"{c}:nll"])),
                )
            )
    r = pd.DataFrame(res)
    r["p_holm"] = holm(r.p)
    r["significant"] = r.p_holm < 0.05
    r["equivalent"] = (r.ci_lo >= -0.01) & (r.ci_hi <= 0.01)
    return r


def verdict(row):
    """Pre-registered reading of a rollout_hybrid - thesis_hybrid cell (spec §6)."""
    outside = not row.equivalent
    if row.significant and outside:
        return "improves" if row.median < 0 else "worse"
    if not row.significant and row.equivalent:
        return "no gain (equivalent)"
    return "inconclusive"


def main():
    m5, m6, out = sys.argv[1], sys.argv[2], sys.argv[3]
    allow = "--allow-missing-lab" in sys.argv
    os.makedirs(out, exist_ok=True)
    d = collect(m5, m6, allow)
    d.to_csv(f"{out}/m6_window_means.csv", index=False)
    R = family(d, "R", [("rollout_hybrid", "thesis_hybrid"), ("rollout_hybrid", "lawnmower")])
    Rp = family(
        d,
        "Rprime",
        [("rollout_hybrid", "rollout_hybrid_d1"), ("rollout_hybrid_d1", "thesis_hybrid")],
    )
    R["verdict"] = [verdict(r) if r.ref == "thesis_hybrid" else "" for r in R.itertuples()]
    stats = pd.concat([R, Rp], ignore_index=True)
    stats.to_csv(f"{out}/m6_stats.csv", index=False)

    strats = ["lawnmower", "thesis_hybrid"] + ROLL
    desc = []
    for b in B:
        g = d[d.b == b]
        for st in strats:
            for col in METRICS:
                desc.append(
                    dict(b=b, strategy=st, metric=col, median=float(np.nanmedian(g[f"{st}:{col}"])))
                )
        lab = (g["rollout_hybrid_lab:nll"] - g["rollout_hybrid:nll"]).dropna()
        if len(lab):
            desc.append(
                dict(
                    b=b,
                    strategy="lab-rollout",
                    metric="nll_diff",
                    median=float(np.median(lab)),
                    n_neg=int((lab < 0).sum()),
                )
            )
    pd.DataFrame(desc).to_csv(f"{out}/m6_descriptive.csv", index=False)

    pd.set_option("display.width", 220)
    print(stats.round(4).to_string(index=False))
    print()
    print(
        pd.DataFrame(desc)
        .pivot_table(index=["strategy"], columns=["metric", "b"], values="median")
        .round(4)
    )


if __name__ == "__main__":
    main()
