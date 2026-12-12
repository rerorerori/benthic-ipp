import glob
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = sys.argv[1], sys.argv[2]


def val(p, b):
    c = pd.read_csv(p)
    return float(c.loc[np.isclose(c.dist_m, b), "nll"].iloc[0])


S = [("entropy_greedy", "Entropy"), ("bald_greedy", "BALD"), ("thesis_hybrid", "Path-cost")]
B = [4000, 5500, 8000]
cols = {4000: "#1b6ca8", 5500: "#7a7a7a", 8000: "#c8553d"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
for ax, (blk, name) in zip(
    axes,
    [("offshore_half_moon_bay", "Half Moon Bay"), ("offshore_bodega_head", "Bodega Head")],
    strict=True,
):
    for i, (st, _lab) in enumerate(S):
        for j, b in enumerate(B):
            d = []
            for w in sorted(glob.glob(f"{root}/runs/gp/{blk}/*")):
                lm = np.mean([val(f"{w}/lawnmower_B{b}_seed{s}/curve.csv", b) for s in range(3)])
                a = np.mean([val(f"{w}/{st}_seed{s}/curve.csv", b) for s in range(3)])
                d.append(a - lm)
            x = i + (j - 1) * 0.25
            ax.scatter(
                np.full(len(d), x) + np.linspace(-0.05, 0.05, len(d)),
                d,
                s=8,
                color=cols[b],
                alpha=0.7,
                label=f"B = {b} m" if i == 0 else None,
            )
            ax.hlines(np.median(d), x - 0.1, x + 0.1, color="k", lw=1.5)
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.set_xticks(range(len(S)))
    ax.set_xticklabels([name_ for _, name_ in S])
    ax.set_title(name, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel(r"$\Delta$NLL vs. lawnmower (nats)", fontsize=8)
axes[0].legend(fontsize=7, frameon=False, loc="upper right")
for ax in axes:
    ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(out, bbox_inches="tight")
print("ok")
