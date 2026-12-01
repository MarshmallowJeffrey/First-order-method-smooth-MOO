"""L_k = sup ||Hess F_k|| on FishWood (over the logit differences), rounded up to two decimals.
    python smoothness.py      -> results/gradient_descent/smoothness.json"""
import json
import math

import numpy as np
from scipy.optimize import minimize

import _setup  # noqa: F401  (one thread, paths)
from mogym import envs
from mogym.oracle import Oracle

model = envs.build("fishwood"); orc = Oracle(model); K, d = model["K"], model["d"]
H_STEP = 1e-5


def theta(z):
    return np.array([z[0], 0., z[1], 0.])


def hess(th):
    """K x d x d Hessians by central differences of the exact Jacobian."""
    H = np.empty((K, d, d))
    for i in range(d):
        e = np.zeros(d); e[i] = H_STEP
        H[:, :, i] = (orc(th + e)[1] - orc(th - e)[1]) / (2 * H_STEP)
    return (H + H.transpose(0, 2, 1)) / 2


def norms(z):
    return np.array([np.abs(np.linalg.eigvalsh(h)).max() for h in hess(theta(z))])


g = np.arange(-30, 30.0001, 0.25)
vals = np.array([[norms((a, b)) for b in g] for a in g])
sup = []
for k in range(K):
    top = np.argsort(-vals[:, :, k].ravel())[:40]
    bestv, bestz = -1., None
    for t in top:
        z0 = np.array([g[t // len(g)], g[t % len(g)]])
        r = minimize(lambda z: -norms(z)[k], z0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-12, maxiter=2000))
        if -r.fun > bestv:
            bestv, bestz = -r.fun, r.x
    fine = np.arange(-0.5, 0.5001, 0.05)
    bestv = max(bestv, max(norms(bestz + np.array([a, b]))[k] for a in fine for b in fine))
    sup.append(float(bestv))
out = dict(sup_hessian_norm=sup, L=[math.ceil(s * 100) / 100 for s in sup])
path = _setup.OUT / "gradient_descent" / "smoothness.json"; path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, indent=1)); print(out)
