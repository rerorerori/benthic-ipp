"""M5c analysis: family C (spec 05c §7) and C' (§11.5) + descriptive tables.

Usage: python -I m5c_analysis.py <m5_root> <m5c_root> <out_dir>
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

m5, m5c, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
B = [4000, 5500, 8000]
BLOCKS = ["offshore_half_moon_bay", "offshore_bodega_head"]
COLS = ["nll", "acc", "ece", "ibv_realised", "mcp"]


def at(path, b, col="nll"):
    c = pd.read_csv(path)
    r = c[np.isclose(c.dist_m, b, atol=1e-6)]
    assert len(r) == 1, (path, b, len(r))
    return float(r[col].iloc[0]) if col in r else np.nan


rows = []
for blk in BLOCKS:
    for wdir in sorted(glob.glob(f"{m5}/runs/gp/{blk}/*_e*")):
        w = os.path.basename(wdir)
        for b in B:
            rec = {"block": blk, "w": w, "b": b}
            rec["lawnmower"] = np.mean(
                [at(f"{wdir}/lawnmower_B{b}_seed{s}/curve.csv", b) for s in range(3)]
            )
            for st in ["entropy_greedy", "bald_greedy", "thesis_hybrid"]:
                rec[st] = np.mean([at(f"{wdir}/{st}_seed{s}/curve.csv", b) for s in range(3)])
            for st in ["ibv_greedy", "ibv_v2", "bv_greedy"]:
                p = f"{m5c}/runs/gp/{blk}/{w}/{st}/b8000/s{{}}/curve.csv"
                rec[st] = np.mean([at(p.format(s), b) for s in range(3)])
                for col in ["acc", "ibv_realised", "mcp"]:
                    rec[f"{st}:{col}"] = np.mean([at(p.format(s), b, col) for s in range(3)])
            rows.append(rec)
d = pd.DataFrame(rows)
assert d.groupby("b").size().eq(20).all(), d.groupby("b").size()
d.to_csv(f"{out}/m5c_window_means.csv", index=False)

rng = np.random.default_rng(42)


def boot_ci(x, n=10_000):
    idx = rng.integers(0, len(x), size=(n, len(x)))
    meds = np.median(x[idx], axis=1)
    return np.percentile(meds, [2.5, 97.5])


def family(name, a, comps):
    res = []
    for c in comps:
        for b in B:
            g = d[d.b == b]
            x = (g[a] - g[c]).values
            p = wilcoxon(x, zero_method="zsplit", alternative="two-sided", method="exact").pvalue
            lo, hi = boot_ci(x)
            res.append(
                dict(family=name, a=a, b_strat=c, budget=b, n=len(x), median=np.median(x),
                     ci_lo=lo, ci_hi=hi, n_neg=int((x < 0).sum()), p=p)
            )
    r = pd.DataFrame(res).sort_values("p").reset_index(drop=True)
    m = len(r)
    r["p_holm"] = np.minimum(np.maximum.accumulate([(m - i) * p for i, p in enumerate(r.p)]), 1)
    r["equiv_0.01"] = (r.ci_lo >= -0.01) & (r.ci_hi <= 0.01)
    return r.sort_values(["b_strat", "budget"])


C = family("C", "ibv_greedy", ["lawnmower", "entropy_greedy", "bald_greedy"])
Cp = family("Cprime", "ibv_v2", ["ibv_greedy", "lawnmower"])
stats = pd.concat([C, Cp])
stats.to_csv(f"{out}/m5c_stats.csv", index=False)

# descriptive: per-block medians of nll for every strategy, and bv_greedy / thesis_hybrid diffs
strats = ["lawnmower", "entropy_greedy", "bald_greedy", "thesis_hybrid", "ibv_greedy", "ibv_v2",
          "bv_greedy"]
desc = d.assign(blk=d.block.str[8:]).groupby(["blk", "b"])[strats].median()
desc_all = d.groupby("b")[strats].median().assign(blk="both").reset_index().set_index(["blk", "b"])
desc = pd.concat([desc, desc_all])
desc.to_csv(f"{out}/m5c_descriptive_nll_median.csv")
extra = []
for st in ["bv_greedy", "thesis_hybrid"]:
    for ref in ["lawnmower", "ibv_greedy"]:
        for b in B:
            g = d[d.b == b]
            x = (g[st] - g[ref]).values
            extra.append(dict(a=st, ref=ref, budget=b, median=np.median(x), n_neg=int((x < 0).sum())))
pd.DataFrame(extra).to_csv(f"{out}/m5c_descriptive_diffs.csv", index=False)
aux = d[d.b == 8000][[f"{s}:{c}" for s in ["ibv_greedy", "ibv_v2", "bv_greedy"]
                      for c in ["acc", "ibv_realised", "mcp"]]].median()
aux.to_csv(f"{out}/m5c_aux_b8000_median.csv")

pd.set_option("display.width", 200)
print(stats.round(4).to_string(index=False))
print()
print(desc.round(4).to_string())
print()
print(pd.DataFrame(extra).round(4).to_string(index=False))
print()
print(aux.round(4).to_string())
