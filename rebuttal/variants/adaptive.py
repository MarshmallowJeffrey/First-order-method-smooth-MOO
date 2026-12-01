"""GRAB as mogym.adaptive, plus a grid order, random first starts and a per-solve profile.
  select   'adaptive': Step 1 of Algorithm 1;  'grid': the weights of G_r (Algorithm 6) in snake order.
  start    'step2': Step 2 of Algorithm 1 at every solve;  'random' (grid only): the first visit of a weight starts from a
           draw of N(0, sigma^2 I), later visits continue its own trajectory.
  profile  per-solve CPU times of the selection, Step 2, the inner steps and the bundle update.
"""
import time

import numpy as np

from mogym import lambda_solvers as ls
from mogym.adam import Adam
from mogym.oracle import Oracle
from mogym.recorder import Recorder


def _grow(n, *arrays):
    if n < len(arrays[0]):
        return arrays
    return tuple(np.concatenate([a, np.empty_like(a)]) for a in arrays)


def adaptive(model, L, budget, path, *, lr, inner_steps, state_tol, checkpoint_count, ccp=None, run_spec=None,
             select="adaptive", start="step2", grid_r=None, sigma=1.0, profile=False):
    K, d = model["K"], model["d"]
    oracle = Oracle(model)
    config = dict(method="GRAB", lr=lr, inner_steps=inner_steps, state_tol=state_tol, budget=budget,
                  L=np.asarray(L).tolist(), selection="envelope" if K == 2 else dict(method="CCP", **ccp),
                  variant=dict(select=select, start=start, grid_r=grid_r, sigma=sigma if start == "random" else None))
    solver = ls.Envelope() if K == 2 else (ls.CCP(K, **ccp) if select == "adaptive" else None)
    pending = []  # select = 'grid': the K = 2 envelope only gives the reported metric and is updated at the checkpoints

    def add_gram(Gi):
        if select == "adaptive":
            solver.add(Gi)
        elif K == 2:
            pending.append(Gi)
    prof = dict(n=[], select=[], step2=[], inner=[], update=[])
    grid = ls.snake_grid(K, grid_r) if select == "grid" else None; visits = 0; gi = None
    rng_init = np.random.default_rng(0); own = {}  # start = 'random': the trajectory of every visited grid weight
    ls.reset_lp_state()
    rec = Recorder(oracle, config, model=model, run_spec=run_spec)
    capacity = budget // (K * inner_steps) + 3
    X = np.empty((capacity, d)); F = np.empty((capacity, K)); J = np.empty((capacity, K, d))
    G = np.empty((capacity, K, K))  # Gram matrices J_i J_i'
    TR = np.empty(capacity, dtype=int); trajs = []  # trajectory of every bundle point; their last iterates and states
    X[0] = 0.; F[0], J[0] = oracle(X[0]); TR[0] = -1; n = 1; count = K
    G[0] = J[0] @ J[0].T; add_gram(G[0])

    def exact_metric():  # K=2: the checkpoint GN is the envelope's exact value
        while pending:
            solver.add(pending.pop(0))
        value, weight = solver.solve()
        return np.sqrt(value), weight

    def no_estimate():  # K>2: the reported metric is computed afterwards on the fixed pool (mogym.points)
        return float("nan"), np.full(K, np.nan)

    metric = exact_metric if K == 2 else no_estimate
    rec.checkpoint(n, F[:n], J[:n], count, metric)
    lambdas = []; continued = 0; lambda_time = 0.
    # checkpoint at the end of the first outer iteration that completes at or after every budget / checkpoint_count calls
    thresholds = np.linspace(0, budget, checkpoint_count + 1)[1:]; threshold = 0
    while count + K <= budget:
        if start == "random" and count + 2 * K > budget:  # a random start and at least one step must fit
            break
        c0 = time.process_time(); t = time.perf_counter()
        if select == "adaptive":
            lam = solver.select()
        else:
            sweep, pos = divmod(visits, len(grid)); visits += 1
            gi = pos if sweep % 2 == 0 else len(grid) - 1 - pos
            lam = np.asarray(grid[gi], dtype=float)
        lambda_time += time.perf_counter() - t; c1 = time.process_time()
        lambdas.append(lam.tolist())
        first = False
        if start == "step2":
            ll = float(L @ lam)
            # Step 2 from the stored values and Gram matrices: ||grad F_lambda(theta_i)||^2 = lambda' Q_i lambda
            scores = F[:n] @ lam - np.einsum("nkl,k,l->n", G[:n], lam, lam) / (2 * ll)
            idx = int(np.argmin(scores)); tid = int(TR[idx])
            if tid >= 0 and np.max(np.abs(trajs[tid]["lam"] - lam)) <= state_tol:  # resume the trajectory
                x = trajs[tid]["x"].copy(); g = trajs[tid]["j"].T @ lam; opt = trajs[tid]["opt"]; continued += 1
            else:  # a new trajectory at theta_0^(t)
                x = X[idx].copy(); g = J[idx].T @ lam; opt = Adam(d, lr)
                tid = len(trajs); trajs.append(dict(opt=opt)); TR[idx] = tid
        elif gi in own:  # start = 'random', a later visit: the grid weight's own trajectory
            tid = own[gi]; x = trajs[tid]["x"].copy(); g = trajs[tid]["j"].T @ lam; opt = trajs[tid]["opt"]; continued += 1
        else:  # start = 'random', the first visit: a random start, evaluated
            x = rng_init.normal(scale=sigma, size=d); f, j = oracle(x); count += K; g = j.T @ lam; opt = Adam(d, lr)
            tid = len(trajs); trajs.append(dict(opt=opt)); own[gi] = tid; first = True
        c2 = time.process_time()
        candidates = [(float(g @ g), x.copy(), f, j)] if first else []
        for _ in range(min(inner_steps - len(candidates), (budget - count) // K)):
            x = opt.step(x, g)
            f, j = oracle(x); g = j.T @ lam; count += K
            candidates.append((float(g @ g), x, f, j))
        trajs[tid].update(x=x.copy(), f=f, j=j, lam=lam.copy())
        c3 = time.process_time()
        best = min(candidates, key=lambda a: a[0])
        X, F, J, G, TR = _grow(n, X, F, J, G, TR)
        X[n], F[n], J[n] = best[1:]; TR[n] = tid
        G[n] = J[n] @ J[n].T; add_gram(G[n]); n += 1
        if profile:
            c4 = time.process_time(); prof["n"].append(n); prof["select"].append(c1 - c0); prof["step2"].append(c2 - c1)
            prof["inner"].append(c3 - c2); prof["update"].append(c4 - c3)
        if threshold < len(thresholds) and count >= thresholds[threshold]:
            gn = rec.checkpoint(n, F[:n], J[:n], count, metric)
            print(f'{model["name"]} GRAB calls={count} GN={gn:.5g}', flush=True)
            while threshold < len(thresholds) and count >= thresholds[threshold]:
                threshold += 1
    if rec.rows[-1]["component_gradients"] != count:
        rec.checkpoint(n, F[:n], J[:n], count, metric)
    extra = dict(lambdas=lambdas, lambda_selection_wall=lambda_time, continued_trajectories=continued, trajectories=len(trajs),
                 lp_count=getattr(solver, "lp_count", 0))
    if profile:
        extra["profile"] = prof
    return rec.finish(path, X[:n], F[:n], J[:n], extra)
