import sys

import numpy as np
import pandas as pd
import rasterio

roots = {
    "offshore_half_moon_bay": sys.argv[1],
    "offshore_bodega_head": sys.argv[1],
    "offshore_pigeon_point": sys.argv[2],
    "offshore_santa_cruz": sys.argv[2],
}
win = pd.read_csv(sys.argv[3])
win = win[win.role == "eval"]
out = []
for blk, root in roots.items():
    v = pd.read_csv(f"{root}/data/processed/{blk}/video_obs.csv")
    with rasterio.open(f"{root}/data/processed/{blk}/label.tif") as src:
        lab = src.read(1)
        tr = src.transform
        cell = tr.a
    rows, cols = rasterio.transform.rowcol(tr, v.x.values, v.y.values)
    v["r"], v["c"] = np.asarray(rows), np.asarray(cols)
    v = v[
        (v.video_class >= 0) & (v.r >= 0) & (v.r < lab.shape[0]) & (v.c >= 0) & (v.c < lab.shape[1])
    ].copy()
    v["m0"] = lab[v.r, v.c]
    v = v[v.m0 != 255]
    # in-eval-window flag
    v["inwin"] = False
    for _, w in win[win.block == blk].iterrows():
        v.loc[
            (v.r >= w.row0) & (v.r < w.row0 + w.h) & (v.c >= w.col0) & (v.c < w.col0 + w.w), "inwin"
        ] = True
    for sub, vv in [("all", v), ("eval_windows", v[v.inwin])]:
        if len(vv) == 0:
            continue
        rec = {"block": blk, "subset": sub, "n": len(vv)}
        for rad in [0, 10, 20]:
            k = int(round(rad / cell))
            hit3 = []
            hitr = []
            for r, c, y in zip(vv.r, vv.c, vv.video_class, strict=True):
                patch = lab[max(r - k, 0) : r + k + 1, max(c - k, 0) : c + k + 1]
                yy, xx = np.ogrid[
                    -min(k, r) : patch.shape[0] - min(k, r), -min(k, c) : patch.shape[1] - min(k, c)
                ]
                m = patch[(yy**2 + xx**2) <= k * k]
                m = m[m != 255]
                hit3.append(y in set(m.tolist()))
                hitr.append((y == 2) in set((m == 2).tolist()))
            rec[f"agree3_r{rad}"] = np.mean(hit3)
            rec[f"agreeRock_r{rad}"] = np.mean(hitr)
        out.append(rec)
        if sub == "all":
            ct = pd.crosstab(vv.video_class, vv.m0, rownames=["video"], colnames=["map"])
            print(blk, "\n", ct.to_string(), "\n")
pd.set_option("display.width", 200)
print(pd.DataFrame(out).round(3).to_string(index=False))
