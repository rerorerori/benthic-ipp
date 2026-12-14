"""Independent M8 analysis (spec 08-learned-features §6 with SAPMA-1).

H runs: M5 runs, except in the 5 windows where H ∩ Z differs from H (SAPMA-1),
where the M8 H_intersect reruns are used instead.

Family L  (primary, 6 tests, Holm): lawnmower {Z - H, HZ - H} x B.
Family L' (exploratory, 12 tests, Holm separate):
    [P - lawnmower]_S - [P - lawnmower]_H for P in {thesis_hybrid, entropy_greedy},
    S in {Z, HZ}, x B.
Descriptive: per-region medians, acc/ece medians, H_intersect - H_m5 in the 5 windows.
Statistics as in m6_analysis.py (shared helpers imported from there).

Usage: python -I m8_analysis.py <m5_root> <m8_root> <out_dir>
"""

import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m6_analysis import B, BLOCKS, METRICS, SEEDS, family, seed_mean  # noqa: E402

SAPMA1 = {"hmb_e00", "hmb_e01", "hmb_e07", "bodega_e05", "bodega_e09"}
PLANNERS = ["thesis_hybrid", "entropy_greedy"]
STRATS = ["lawnmower"] + PLANNERS


def m5_paths(wdir, st, b):
    if st == "lawnmower":
        return [f"{wdir}/lawnmower_B{b}_seed{s}/curve.csv" for s in SEEDS]
    return [f"{wdir}/{st}_seed{s}/curve.csv" for s in SEEDS]


def m8_paths(root, fs, blk, w, st, b):
    bb = b if st == "lawnmower" else 8000
    return [f"{root}/runs/gp/{fs}/{blk}/{w}/{st}/b{bb}/s{s}/curve.csv" for s in SEEDS]


def collect(m5, m8):
    rows, sens = [], []
    for blk in BLOCKS:
        wdirs = sorted(glob.glob(f"{m5}/runs/gp/{blk}/*_e*"))
        assert len(wdirs) == 10, (blk, len(wdirs))
        for wdir in wdirs:
            w = os.path.basename(wdir)
            for b in B:
                rec = {"block": blk, "w": w, "b": b}
                for st in STRATS:
                    for col in METRICS:
                        h_m5 = seed_mean(m5_paths(wdir, st, b), b, col)
                        if w in SAPMA1:
                            h = seed_mean(m8_paths(m8, "H_intersect", blk, w, st, b), b, col)
                            if col == "nll":
                                sens.append(dict(block=blk, w=w, b=b, strategy=st, h_m5=h_m5, h_int=h, diff=h - h_m5))
                        else:
                            h = h_m5
                        rec[f"H_{st}:{col}"] = h
                        for fs in ["Z", "HZ"]:
                            rec[f"{fs}_{st}:{col}"] = seed_mean(m8_paths(m8, fs, blk, w, st, b), b, col)
                for fs in ["H", "Z", "HZ"]:
                    for p in PLANNERS:
                        rec[f"{fs}_{p}-lm:nll"] = rec[f"{fs}_{p}:nll"] - rec[f"{fs}_lawnmower:nll"]
                rows.append(rec)
    d = pd.DataFrame(rows)
    assert d.groupby("b").size().eq(20).all()
    return d, pd.DataFrame(sens)


def main():
    m5, m8, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    d, sens = collect(m5, m8)
    d.to_csv(f"{out}/m8_window_means.csv", index=False)
    fl = family(d, "L", [("Z_lawnmower", "H_lawnmower"), ("HZ_lawnmower", "H_lawnmower")])
    flp = family(d, "Lprime", [(f"{fs}_{p}-lm", f"H_{p}-lm") for p in PLANNERS for fs in ["Z", "HZ"]])
    stats = pd.concat([fl, flp], ignore_index=True)
    stats.to_csv(f"{out}/m8_stats.csv", index=False)
    pd.set_option("display.width", 250)
    print(stats.round(4).to_string(index=False))
    cols = [c for c in d.columns if ":" in c and "-lm" not in c]
    desc = d.groupby(["block", "b"])[cols].median().T
    desc.to_csv(f"{out}/m8_descriptive_median_by_region.csv")
    pooled = d.groupby("b")[cols].median().T
    pooled.to_csv(f"{out}/m8_descriptive_median.csv")
    print(pooled.round(4).to_string())
    s = sens.groupby(["strategy", "b"])["diff"].agg(["median", "mean"])
    s.to_csv(f"{out}/m8_h_intersect_vs_m5.csv")
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
