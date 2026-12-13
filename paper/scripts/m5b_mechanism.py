"""Mechanism for M5b Family A: path overlap (Jaccard of final observed masks, b8000)
between T in {0.5, 2} and T=1 (M5), vs the T=1 seed-to-seed baseline; and the final
uncertainty-error correlation rho_ent_err per condition."""
import sys, glob, os, numpy as np, pandas as pd
m5, m5b = sys.argv[1], sys.argv[2]
def J(a, b): return (a & b).sum() / max((a | b).sum(), 1)
rows = []
for p in glob.glob(f"{m5}/runs/gp/*/*/*_seed*/trajectory.npz"):
    run = os.path.basename(os.path.dirname(p)); strat, seed = run.rsplit("_seed", 1)
    if strat not in ("entropy_greedy", "bald_greedy", "thesis_hybrid"): continue
    blk, win = p.replace("\\", "/").split("/")[-4:-2]
    m1 = np.load(p)["observed_mask"]
    other = (int(seed) + 1) % 3
    po = p.replace(f"_seed{seed}", f"_seed{other}")
    base = J(m1, np.load(po)["observed_mask"]) if os.path.exists(po) else np.nan
    r = dict(block=blk, window=win, strategy=strat, seed=int(seed), J_T1_seeds=base)
    for c in ("T05", "T2"):
        q = f"{m5b}/runs/{c}/gp/{blk}/{win}/{strat}/b8000/s{seed}"
        if os.path.exists(f"{q}/trajectory.npz"):
            r[f"J_{c}_T1"] = J(m1, np.load(f"{q}/trajectory.npz")["observed_mask"])
            cv = pd.read_csv(f"{q}/curve.csv"); r[f"rho_{c}"] = cv["rho_ent_err"].dropna().iloc[-1] if "rho_ent_err" in cv else np.nan
    q = f"{m5b}/runs/CV/gp/{blk}/{win}/{strat}/b8000/s{seed}/curve.csv"
    if os.path.exists(q):
        cv = pd.read_csv(q); r["rho_CV"] = cv["rho_ent_err"].dropna().iloc[-1]
    rows.append(r)
d = pd.DataFrame(rows)
w = d.groupby(["strategy", "block", "window"]).mean(numeric_only=True).reset_index()
print("windows per strategy:", w.groupby("strategy").size().to_dict())
print(w.groupby("strategy")[[c for c in w.columns if c.startswith(("J_", "rho_"))]].median().round(3).to_string())
d.to_csv(sys.argv[3], index=False)
