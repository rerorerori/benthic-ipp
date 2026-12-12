import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

root = sys.argv[1]
B = [4000, 5500, 8000]


def val(path, b):
    c = pd.read_csv(path)
    r = c[np.isclose(c.dist_m, b, atol=1e-6)]
    assert len(r) == 1, (path, b, len(r))
    return float(r.nll.iloc[0])


rows = []
for blk in ["offshore_half_moon_bay", "offshore_bodega_head"]:
    for wdir in sorted(glob.glob(f"{root}/runs/gp/{blk}/*")):
        w = os.path.basename(wdir)
        assert "_e" in w, w
        for b in B:
            lm = np.mean([val(f"{wdir}/lawnmower_B{b}_seed{s}/curve.csv", b) for s in range(3)])
            for st in ["random", "entropy_greedy", "bald_greedy", "thesis_hybrid"]:
                a = np.mean([val(f"{wdir}/{st}_seed{s}/curve.csv", b) for s in range(3)])
                rows.append((blk, w, b, st, a - lm))
d = pd.DataFrame(rows, columns=["block", "w", "b", "st", "diff"])
res = []
for (blk, b, st), g in d.groupby(["block", "b", "st"]):
    x = g["diff"].values
    p = wilcoxon(x, zero_method="zsplit", alternative="two-sided", method="exact").pvalue
    res.append((st, b, blk, len(x), np.median(x), (x < 0).sum(), p))
r = (
    pd.DataFrame(res, columns=["st", "b", "blk", "n", "med", "nneg", "p"])
    .sort_values("p")
    .reset_index(drop=True)
)
m = len(r)
adj = np.maximum.accumulate([(m - i) * p for i, p in enumerate(r.p)])
r["holm"] = np.minimum(adj, 1)
ref = pd.read_csv(f"{root}/stats_primary.csv")
ref = ref[ref.family == "primary_gp_nll"][
    ["strategy", "budget_m", "block", "median_diff", "n_neg", "p_holm"]
]
mg = r.merge(ref, left_on=["st", "b", "blk"], right_on=["strategy", "budget_m", "block"])
mg["dmed"] = (mg.med - mg.median_diff).abs()
mg["dholm"] = (mg.holm - mg.p_holm).abs()
print(
    "tests",
    m,
    "merged",
    len(mg),
    "max|dmed|",
    mg.dmed.max(),
    "max|dholm|",
    mg.dholm.max(),
    "nneg_eq",
    (mg.nneg == mg.n_neg).all(),
)
print(r.assign(blk=r.blk.str[8:12]).round(4).sort_values(["st", "blk", "b"]).to_string(index=False))
