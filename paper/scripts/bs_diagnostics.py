"""Backscatter diagnostics: band correlations, label mix per sensor and near seams,
and errors of a diagnostic classifier by sensor / seam distance (spatial split)."""
import sys, json, numpy as np, rasterio
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
root = sys.argv[1]; out = {}
for blk in ["offshore_half_moon_bay", "offshore_bodega_head"]:
    d = f"{root}/data/processed/{blk}"
    F = rasterio.open(f"{d}/features.tif").read().astype("f4")
    names = json.load(open(f"{d}/features_meta.json"))["band_names"]
    src = rasterio.open(f"{d}/bs_source.tif").read(1)
    lab = rasterio.open(f"{d}/label.tif").read(1)
    fv = rasterio.open(f"{d}/feat_valid.tif").read(1) > 0
    sensors = [m["sensor"] for m in json.load(open(f"{d}/meta.json"))["backscatter_mosaic"]]
    ok = fv & np.isin(lab, [0, 1, 2]) & (src != 255) & np.all(np.isfinite(F), 0)
    # seam = boundary between sensors
    seam = np.zeros_like(ok)
    for ax in (0, 1):
        dif = np.diff(src.astype(int), axis=ax) != 0
        valid_pair = (np.take(src, range(src.shape[ax]-1), ax) != 255) & (np.take(src, range(1, src.shape[ax]), ax) != 255)
        m = dif & valid_pair
        if ax == 0: seam[:-1] |= m
        else: seam[:, :-1] |= m
    dist = ndimage.distance_transform_edt(~seam) * 5.0
    bi = [names.index(n) for n in names if n.startswith("bs")]
    X = F[:, ok].T; y = lab[ok]; s = src[ok]; ds = dist[ok]
    C = np.corrcoef(X[:, bi][np.random.default_rng(0).choice(len(X), 200000, replace=False)].T)
    r = {"bs_bands": [names[i] for i in bi], "corr": np.round(C, 3).tolist()}
    r["label_mix_by_sensor"] = {sensors[k]: np.round(np.bincount(y[s == k], minlength=3) / max((s == k).sum(), 1), 3).tolist() for k in np.unique(s)}
    bins = [0, 25, 100, 250, 1e9]
    r["label_mix_by_seamdist"] = {f"{bins[i]}-{bins[i+1]}m": np.round(np.bincount(y[(ds >= bins[i]) & (ds < bins[i+1])], minlength=3) / max(((ds >= bins[i]) & (ds < bins[i+1])).sum(), 1), 3).tolist() for i in range(4)}
    # diagnostic classifier: west half train, east half test
    cols = np.where(ok)[1]; mid = np.median(cols)
    tr, te = cols < mid, cols >= mid
    rng = np.random.default_rng(0)
    itr = rng.choice(np.where(tr)[0], min(150000, tr.sum()), replace=False)
    res = {}
    for tag, fi in [("all17", list(range(len(names)))), ("bathy10", [i for i in range(len(names)) if i not in bi])]:
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(X[itr][:, fi], y[itr])
        p = clf.predict(X[te][:, fi]); c = p == y[te]
        res[tag] = {"acc": round(float(c.mean()), 3),
                    "by_sensor": {sensors[k]: [round(float(c[s[te] == k].mean()), 3), int((s[te] == k).sum())] for k in np.unique(s[te])},
                    "by_seamdist": {f"{bins[i]}-{bins[i+1]}m": [round(float(c[(ds[te] >= bins[i]) & (ds[te] < bins[i+1])].mean()), 3), int(((ds[te] >= bins[i]) & (ds[te] < bins[i+1])).sum())] for i in range(4)}}
    r["diag_clf_west_train_east_test"] = res
    out[blk] = r
print(json.dumps(out, indent=1))
