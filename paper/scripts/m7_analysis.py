"""Independent M7 analysis (spec 07-feature-cover §6 with SAPMA-1).

Family F  (primary, 6 tests, Holm): fcover_hybrid - {lawnmower, thesis_hybrid} x B.
Family F' (exploratory, 5 tests, Holm separate): fcover_ent_hybrid - fcover_hybrid x B;
    cover_then_adapt - {lawnmower, thesis_hybrid} at B = 8000 only (SAPMA-1).
Statistics as in m6_analysis.py (shared helpers imported from there).

Usage: python -I m7_analysis.py <m5_root> <m7_root> <out_dir>
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m6_analysis import B, BLOCKS, METRICS, SEEDS, family, holm, seed_mean  # noqa: E402

M7 = ["fcover_hybrid", "fcover_ent_hybrid", "cover_then_adapt"]


def collect(m5, m7):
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
                    for st in M7:
                        rec[f"{st}:{col}"] = seed_mean(
                            [f"{m7}/runs/gp/{blk}/{w}/{st}/b8000/s{s}/curve.csv" for s in SEEDS], b, col
                        )
                rows.append(rec)
    d = pd.DataFrame(rows)
    assert d.groupby("b").size().eq(20).all()
    return d


def main():
    m5, m7, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    d = collect(m5, m7)
    d.to_csv(f"{out}/m7_window_means.csv", index=False)
    f = family(d, "F", [("fcover_hybrid", "lawnmower"), ("fcover_hybrid", "thesis_hybrid")])
    fp = family(
        d,
        "Fprime",
        [("fcover_ent_hybrid", "fcover_hybrid"), ("cover_then_adapt", "lawnmower"), ("cover_then_adapt", "thesis_hybrid")],
    )
    fp = fp[(fp.a == "fcover_ent_hybrid") | (fp.budget == 8000)].copy()
    fp["p_holm"] = holm(fp.p)
    fp["significant"] = fp.p_holm < 0.05
    stats = pd.concat([f, fp], ignore_index=True)
    stats.to_csv(f"{out}/m7_stats.csv", index=False)
    pd.set_option("display.width", 250)
    print(stats.round(4).to_string(index=False))
    desc = d.groupby("b")[[c for c in d.columns if ":" in c]].median().T
    desc.to_csv(f"{out}/m7_descriptive_median.csv")
    print(desc.round(4).to_string())


if __name__ == "__main__":
    main()
