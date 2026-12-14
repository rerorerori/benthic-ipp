"""Independent audit of the M5b secondary families (NZ10, NZ20, EDL, ENS temperature).

Recomputed from raw curve.csv files of M5 (T=1 references) and M5b, without importing
the M5b analysis code, and compared with AG's results/m5b/stats_secondary.csv.

Usage: python -I m5b_secondary_audit.py <m5_root> <m5b_root>
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

m5, m5b = sys.argv[1], sys.argv[2]
B = [4000, 5500, 8000]
BLOCKS = ["offshore_half_moon_bay", "offshore_bodega_head"]
PREFIX = {"offshore_half_moon_bay": "hmb_e", "offshore_bodega_head": "bodega_e"}


def at(path, b, col):
    c = pd.read_csv(path)
    r = c[np.isclose(c.dist_m, b, atol=1e-6)]
    assert len(r) == 1, (path, b, len(r))
    return float(r[col].iloc[0])


def m5_path(model, blk, w, st, b, s):
    sub = f"lawnmower_B{b}_seed{s}" if st == "lawnmower" else f"{st}_seed{s}"
    return f"{m5}/runs/{model}/{blk}/{w}/{sub}/curve.csv"


def m5b_path(cond, model, blk, w, st, b, s):
    bb = b if st == "lawnmower" else 8000
    return f"{m5b}/runs/{cond}/{model}/{blk}/{w}/{st}/b{bb}/s{s}/curve.csv"


def windows(blk):
    return sorted(x for x in os.listdir(f"{m5}/runs/gp/{blk}") if x.startswith(PREFIX[blk]))


def family(name, cond, model, ref_model, strategies):
    res = []
    for st in strategies:
        for b in B:
            x = []
            for blk in BLOCKS:
                for w in windows(blk):
                    a = np.mean([at(m5b_path(cond, model, blk, w, st, b, s), b, "nll_recon") for s in range(3)])
                    r = np.mean([at(m5_path(ref_model, blk, w, st, b, s), b, "nll") for s in range(3)])
                    x.append(a - r)
            x = np.array(x)
            assert len(x) == 20
            p = wilcoxon(x, zero_method="zsplit", alternative="two-sided", method="exact").pvalue
            res.append(dict(family=name, strategy=st, budget_m=b, median=np.median(x), n_neg=int((x < 0).sum()), p=p))
    r = pd.DataFrame(res)
    order = np.argsort(r.p.values)
    adj = np.empty(len(r))
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(r) - k) * r.p.values[i])
        adj[i] = min(run, 1.0)
    r["p_holm"] = adj
    return r


fams = [
    family("secondary_NZ10_vs_T1", "NZ10", "gp", "gp", ["bald_greedy", "thesis_hybrid", "lawnmower"]),
    family("secondary_NZ20_vs_T1", "NZ20", "gp", "gp", ["bald_greedy", "thesis_hybrid", "lawnmower"]),
    family(
        "secondary_EDL_vs_GP", "EDL", "edl", "gp",
        ["entropy_greedy", "bald_greedy", "thesis_hybrid", "lawnmower"],
    ),
]
ens = pd.concat(
    [
        family("ENS-T05", "ENS-T05", "ensemble", "ensemble", ["entropy_greedy", "bald_greedy", "thesis_hybrid"]),
        family("ENS-T2", "ENS-T2", "ensemble", "ensemble", ["entropy_greedy", "bald_greedy", "thesis_hybrid"]),
    ]
)
# AG pools both ENS contrasts in one Holm family of 18; recompute Holm over the pooled set.
p = ens.p.values
order = np.argsort(p)
adj = np.empty(len(p))
run = 0.0
for k, i in enumerate(order):
    run = max(run, (len(p) - k) * p[i])
    adj[i] = min(run, 1.0)
ens["p_holm"] = adj
ens["contrast_prefix"] = ens.family
ens["family"] = "secondary_ENS_temp"
mine = pd.concat(fams + [ens], ignore_index=True)

ag = pd.read_csv(f"{m5b}/stats_secondary.csv")
ag = ag[ag.family.isin(mine.family.unique())]
ag["contrast_prefix"] = ag.contrast.str.split("(").str[0]
rows = []
for r in mine.itertuples():
    g = ag[(ag.family == r.family) & (ag.strategy == r.strategy) & (ag.budget_m == r.budget_m)]
    if r.family == "secondary_ENS_temp":
        g = g[g.contrast_prefix == r.contrast_prefix]
    assert len(g) == 1, (r.family, r.strategy, r.budget_m, len(g))
    g = g.iloc[0]
    rows.append(
        dict(
            family=r.family, cp=getattr(r, "contrast_prefix", ""), strategy=r.strategy, b=r.budget_m,
            median=r.median, ag_median=g.median_diff, n_neg=r.n_neg, ag_n_neg=g.n_neg,
            p_holm=r.p_holm, ag_p_holm=g.p_holm,
        )
    )
cmp = pd.DataFrame(rows)
print(
    "cells", len(cmp),
    "max|dmedian|", float((cmp["median"] - cmp.ag_median).abs().max()),
    "max|dholm|", float((cmp.p_holm - cmp.ag_p_holm).abs().max()),
    "n_neg equal", bool((cmp.n_neg == cmp.ag_n_neg).all()),
)
pd.set_option("display.width", 200)
print(cmp.round(4).to_string(index=False))
