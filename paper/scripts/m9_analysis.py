"""Independent M9 analysis (spec 09-nav-drift §6, with SAPMA-1).

kappa = 0 is the M5 run (not rerun; T9.1 shows bit-identity). kappa > 0 runs from M9:
lawnmower per budget, thesis_hybrid at b8000 read at the budget distance.

Family N  (primary, 12 tests, Holm): [S]_kappa - [S]_0, S in {lawnmower, thesis_hybrid}, kappa x B.
Family N' (6 tests, Holm separate):  [thesis_hybrid - lawnmower]_kappa - [...]_0, kappa x B.
Descriptive: per-region medians; end-of-mission |e|, label loss, mislabel fraction per run.

Usage: python -I m9_analysis.py <m5_root> <m9_root> <out_dir>
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m6_analysis import B, BLOCKS, METRICS, SEEDS, family, seed_mean  # noqa: E402

KAPPAS = ["0.001", "0.005"]
STRATS = ["lawnmower", "thesis_hybrid"]
RUNCOLS = ["drift_m", "n_lost_true", "n_obs_events", "frac_mislabeled"]


def m5_paths(wdir, st, b):
    if st == "lawnmower":
        return [f"{wdir}/lawnmower_B{b}_seed{s}/curve.csv" for s in SEEDS]
    return [f"{wdir}/{st}_seed{s}/curve.csv" for s in SEEDS]


def m9_paths(root, k, blk, w, st, b):
    bb = b if st == "lawnmower" else 8000
    return [f"{root}/runs/gp/k{k}/{blk}/{w}/{st}/b{bb}/s{s}/curve.csv" for s in SEEDS]


def tag(k):
    return "k0" if k is None else f"k{k}"


def collect(m5, m9):
    rows, runs = [], []
    for blk in BLOCKS:
        wdirs = sorted(glob.glob(f"{m5}/runs/gp/{blk}/*_e*"))
        assert len(wdirs) == 10, (blk, len(wdirs))
        for wdir in wdirs:
            w = os.path.basename(wdir)
            for b in B:
                rec = {"block": blk, "w": w, "b": b}
                for st in STRATS:
                    for col in METRICS:
                        rec[f"k0_{st}:{col}"] = seed_mean(m5_paths(wdir, st, b), b, col)
                        for k in KAPPAS:
                            rec[f"k{k}_{st}:{col}"] = seed_mean(m9_paths(m9, k, blk, w, st, b), b, col)
                    for k in KAPPAS:
                        for p in m9_paths(m9, k, blk, w, st, b):
                            c = pd.read_csv(p)
                            r = c[np.isclose(c.dist_m, b, atol=1e-6)].iloc[0]
                            runs.append(dict(block=blk, w=w, b=b, strategy=st, kappa=float(k),
                                             **{x: float(r[x]) for x in RUNCOLS}))
                for k in [None, *KAPPAS]:
                    rec[f"{tag(k)}_th-lm:nll"] = rec[f"{tag(k)}_thesis_hybrid:nll"] - rec[f"{tag(k)}_lawnmower:nll"]
                rows.append(rec)
    d = pd.DataFrame(rows)
    assert d.groupby("b").size().eq(20).all()
    r = pd.DataFrame(runs)
    r["loss_frac"] = r.n_lost_true / r.n_obs_events
    return d, r


def main():
    m5, m9, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    d, runs = collect(m5, m9)
    d.to_csv(f"{out}/m9_window_means.csv", index=False)
    runs.to_csv(f"{out}/m9_run_drift.csv", index=False)
    fn = family(d, "N", [(f"k{k}_{st}", f"k0_{st}") for st in STRATS for k in KAPPAS])
    fnp = family(d, "Nprime", [(f"k{k}_th-lm", "k0_th-lm") for k in KAPPAS])
    stats = pd.concat([fn, fnp], ignore_index=True)
    stats.to_csv(f"{out}/m9_stats.csv", index=False)
    pd.set_option("display.width", 250)
    print(stats.drop(columns=["family"]).round(4).to_string(index=False))
    cols = [c for c in d.columns if ":" in c]
    pooled = d.groupby("b")[cols].median().T
    pooled.to_csv(f"{out}/m9_descriptive_median.csv")
    d.groupby(["block", "b"])[cols].median().T.to_csv(f"{out}/m9_descriptive_median_by_region.csv")
    print(pooled.round(4).to_string())
    q = runs.groupby(["kappa", "strategy", "b"]).agg(
        e_med=("drift_m", "median"), loss_med=("loss_frac", "median"), loss_max=("loss_frac", "max"),
        mis_med=("frac_mislabeled", "median"), mis_q25=("frac_mislabeled", lambda x: x.quantile(0.25)),
        mis_q75=("frac_mislabeled", lambda x: x.quantile(0.75)))
    q.to_csv(f"{out}/m9_run_drift_summary.csv")
    print(q.round(4).to_string())


if __name__ == "__main__":
    main()
