"""GRAB and the uniform grid (one pass) on FishWood with GD at given tolerances."""
import time

import numpy as np

from mogym import envs
from mogym import lambda_solvers as ls
from mogym.oracle import Oracle

L = np.array([0.20, 0.34])  # smoothness bounds of the two objectives (smoothness.py)
M = 5
model = envs.build("fishwood"); orc = Oracle(model); K, d = model["K"], model["d"]
pt = time.process_time


class Bundle:
    def __init__(self, cap=1 << 16):
        self.X = np.empty((cap, d)); self.F = np.empty((cap, K)); self.J = np.empty((cap, K, d)); self.G = np.empty((cap, K, K)); self.n = 0

    def add(self, x, f, j):
        if self.n == len(self.X):
            for a in ("X", "F", "J", "G"):
                arr = getattr(self, a); setattr(self, a, np.concatenate([arr, np.empty_like(arr)]))
        i = self.n; self.X[i] = x; self.F[i] = f; self.J[i] = j; self.G[i] = j @ j.T; self.n += 1
        return i


def step2(B, lam):
    n = B.n; Ll = float(lam @ L)
    score = B.F[:n] @ lam - np.einsum("k,nkl,l->n", lam, B.G[:n], lam) / (2 * Ll)
    return int(np.argmin(score))


def solve(B, i0, lam, cnt):
    """M GD steps from bundle point i0; returns every iterate (x, f, j)."""
    x = B.X[i0].copy(); g = B.J[i0].T @ lam; out = []
    for _ in range(M):
        x = x - g / float(lam @ L); f, j = orc(x); cnt[0] += K
        g = j.T @ lam; out.append((x.copy(), f, j))
    return out


def start():
    B = Bundle(); cnt = [0]
    x0 = np.zeros(d); f, j = orc(x0); cnt[0] += K; B.add(x0, f, j)
    return B, cnt


def certificate(B):
    """One exact envelope of the bundle from scratch: (CPU seconds, max_lambda GN)."""
    c = pt(); s = ls.Envelope()
    for q in B.G[:B.n]:
        s.add(q)
    v, _ = s.solve()
    return pt() - c, float(np.sqrt(v))


def run_grab(eps):
    eps = sorted(eps, reverse=True)
    B, cnt = start(); t = dict(select=0., insert=0., improvement=0.)
    env = ls.Envelope(); c = pt(); env.add(B.G[0]); t["insert"] += pt() - c
    first, it = {}, 0
    while True:
        c = pt(); v, lam = env.solve(); gn = float(np.sqrt(v)); t["select"] += pt() - c
        for e in eps:
            if str(e) not in first and gn <= e:
                first[str(e)] = dict(calls=cnt[0], bundle=B.n, outer=it, gn=gn, **{k: float(x) for k, x in t.items()})
        if gn <= eps[-1]:
            break
        it += 1
        c = pt(); i0 = step2(B, lam); its = solve(B, i0, lam, cnt); t["improvement"] += pt() - c
        for x, f, j in its:
            B.add(x, f, j); c = pt(); env.add(B.G[B.n - 1]); t["insert"] += pt() - c
    for e, rec in first.items():
        rec["improvement_total"] = rec["improvement"] + rec["insert"]
    return dict(method="grab", eps=eps, first=first, calls=cnt[0], bundle=B.n, outer=it)


def run_ud(r, eps):
    eps = sorted(eps, reverse=True)
    B, cnt = start(); tm = dict(improvement=0., step2=0.)
    mon = ls.Envelope(); mon.add(B.G[0]); grid = np.asarray(ls.snake_grid(K, r), float)  # K = 2: lambda_1 = 0, 1/r, ..., 1
    first, gn = {}, float(np.sqrt(mon.solve()[0]))
    for visit, lam in enumerate(grid, 1):
        c = pt(); i0 = step2(B, lam); tm["step2"] += pt() - c
        c = pt(); its = solve(B, i0, lam, cnt); tm["improvement"] += pt() - c
        for x, f, j in its:
            B.add(x, f, j); mon.add(B.G[B.n - 1])
        gn = float(np.sqrt(mon.solve()[0]))
        for e in eps:
            if str(e) not in first and gn <= e:
                cc, _ = certificate(B)
                first[str(e)] = dict(calls=cnt[0], bundle=B.n, gn=gn, visits=visit, cpu=dict(tm), cert_scratch_cpu=cc)
        if len(first) == len(eps):
            break
    end_cert, end_gn = certificate(B)
    return dict(method="ud", r=r, grid_points=len(grid), eps=eps, first=first, calls=cnt[0], bundle=B.n, final_gn=gn,
                cpu=tm, end_gn=end_gn, end_cert_scratch_cpu=end_cert)
