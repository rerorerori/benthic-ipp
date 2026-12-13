"""Independent check of the M5c IBV planner.

Run from the M5c worktree: uv run python ibv_crosscheck.py

Compares extract_svgp_var_and_cov with a whitened SVGP posterior computed by hand in float64,
checks chunk invariance and the model's own predictive variance,
and checks the utility against loops.
"""

import numpy as np
import torch
from benthic.ipp.ibv import compute_ibv_utility_from_moments, extract_svgp_var_and_cov

from benthic.models.gp import SparseGPClassifier

rng = np.random.default_rng(0)
X = rng.normal(size=(400, 4))
y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0.8).astype(int)
gp = SparseGPClassifier(3, n_inducing=32, epochs=40, seed=0).fit(X, y)
xc, xr = rng.normal(size=(60, 4)), rng.normal(size=(25, 4))
var, cov = extract_svgp_var_and_cov(gp, xc, xr, chunk_size=1024)
var7, cov7 = extract_svgp_var_and_cov(gp, xc, xr, chunk_size=7)
print(
    "chunk invariance  max|dvar|", np.abs(var - var7).max(), " max|dcov|", np.abs(cov - cov7).max()
)

# --- manual whitened SVGP posterior in float64 from the fitted parameters ---
m = gp._model
bvs = m.variational_strategy.base_variational_strategy
Z = bvs.inducing_points.detach().double().numpy()
print("Z shape", Z.shape)
Zall = Z if Z.ndim == 3 else np.repeat(Z[None], 3, 0)
vd = bvs._variational_distribution
mu_v = vd.variational_mean.detach().double().numpy()  # (K, M)
Lv = np.tril(vd.chol_variational_covar.detach().double().numpy())  # (K, M, M)
os_ = m.covar_module.outputscale.detach().double().numpy().reshape(-1)
ls = m.covar_module.base_kernel.lengthscale.detach().double().numpy().reshape(len(os_), -1)


def k(a, b, kk):
    d = (a[:, None, :] - b[None, :, :]) / ls[kk]
    return os_[kk] * np.exp(-0.5 * (d**2).sum(-1))


xs = (
    np.concatenate([gp._standardize(xc), gp._standardize(xr)]).astype(np.float32).astype(np.float64)
)
nc = len(xc)
worst_v = worst_c = 0.0
rel = []
for kk in range(3):
    Z = Zall[kk]
    Kuu = k(Z, Z, kk)
    L = np.linalg.cholesky(Kuu + 1e-6 * os_[kk] * np.eye(len(Z)))
    A = np.linalg.solve(L, k(Z, xs, kk))  # L^{-1} K_u*
    S = Lv[kk] @ Lv[kk].T
    C = k(xs, xs, kk) + A.T @ (S - np.eye(len(Z))) @ A
    v_ref, c_ref = np.diag(C)[:nc], C[:nc, nc:]
    worst_v = max(worst_v, np.abs(v_ref - var[kk]).max())
    worst_c = max(worst_c, np.abs(c_ref - cov[kk]).max())
    rel.append(np.corrcoef(c_ref.ravel(), cov[kk].ravel())[0, 1])
print(
    "manual posterior  max|dvar|",
    worst_v,
    " max|dcov|",
    worst_c,
    " corr(cov)",
    np.round(rel, 6),
    " typical var",
    np.median(var),
    " typical |cov|",
    np.median(np.abs(cov)),
)

# --- marginal variance from the model's own predictive path ---
with torch.no_grad():
    out = m(torch.as_tensor(gp._standardize(xc), dtype=torch.float32))
print("model predictive  max|dvar|", np.abs(out.variance.double().numpy().T - var).max())

# --- utility vs explicit loops ---
p = rng.dirichlet(np.ones(3), size=25)
u = compute_ibv_utility_from_moments(p, var, cov, 1.0)
ub = np.zeros(nc)
for c in range(nc):
    for kk in range(3):
        for j in range(25):
            ub[c] += (
                (p[j, kk] * (1 - p[j, kk])) ** 2 * cov[kk, c, j] ** 2 / (max(var[kk, c], 0) + 1.0)
            )
print(
    "utility loops     max|du|",
    np.abs(u - ub).max(),
    " ranking same",
    (np.argsort(-u)[:10] == np.argsort(-ub)[:10]).all(),
)
