"""SURF with GD: Step 2 starts, every iterate kept, slots back and forth; records when each tolerance is certified."""
import time

import numpy as np
from scipy.interpolate import PchipInterpolator

from mogym import plateau as plateau_rule
from mogym.lambda_solvers import Envelope
from mogym.oracle import Oracle
from mogym.recorder import Recorder
from mogym.uniform import BundleMetric


def surf(model, N_segments, path, *, L, eps, rounds, inner_steps, every, budget, rule, alpha=0.3, fine_grid=2001,
         call_cap=0, run_spec=None):
    if model["K"] != 2:
        raise ValueError("SURF Algorithm 1 is defined for K=2")
    K, d = model["K"], model["d"]
    L = np.asarray(L, float); eps = sorted(eps, reverse=True)
    oracle = Oracle(model)
    rec = Recorder(oracle, dict(method="SURF", N_segments=N_segments, rounds=rounds, alpha=alpha, inner_steps=inner_steps,
                                optimizer="GD", L=L.tolist(), eps=eps, fine_grid=fine_grid, plateau_rule=rule,
                                checkpoint_every=every, checkpoint_budget=budget, call_cap=call_cap),
                   model=model, run_spec=run_spec)
    steps = 0
    x0 = np.zeros(d)
    f0, j0 = oracle(x0)  # theta_0: evaluated once, counted (K), inside the training time
    metric = BundleMetric(K, None); nb = [0]
    BX = np.empty((256, d)); BF = np.empty((256, K)); BJ = np.empty((256, K, d)); BG = np.empty((256, K, K))

    def badd(x_, f_, j_):  # append to the cumulative bundle (metric and the store used by Step 2)
        nonlocal BX, BF, BJ, BG
        n_ = nb[0]
        if n_ == len(BX):
            BX = np.concatenate([BX, np.empty_like(BX)]); BF = np.concatenate([BF, np.empty_like(BF)])
            BJ = np.concatenate([BJ, np.empty_like(BJ)]); BG = np.concatenate([BG, np.empty_like(BG)])
        BX[n_], BF[n_], BJ[n_], BG[n_] = x_, f_, j_, j_ @ j_.T
        metric.add(j_); nb[0] += 1
    badd(x0, f0, j0)
    mon = dict(env=Envelope(), n=0, cpu=0., first={}, checks=0)
    wt = [0.]  # weight-update CPU so far

    def monitor():  # exact envelope of the cumulative bundle, timed separately (not part of the reported CPU)
        c0 = time.process_time()
        for q in BG[mon["n"]:nb[0]]:
            mon["env"].add(q)
        mon["n"] = nb[0]; gnow = float(np.sqrt(mon["env"].solve()[0])); mon["checks"] += 1
        for e in eps:
            if e not in mon["first"] and gnow <= e:
                cs = time.process_time(); es = Envelope()
                for q in BG[:nb[0]]:
                    es.add(q)
                es.solve(); cs = time.process_time() - cs
                mon["first"][e] = dict(calls=K * (steps + 1), bundle=nb[0], gn=gnow, wupd_cpu=wt[0],
                                       train_cpu=c0 - rec.c0 - rec.evalcpu - mon["cpu"], cert_scratch_cpu=cs)
        mon["cpu"] += time.process_time() - c0
        return gnow
    rec.checkpoint(1, f0[None], j0[None], K, metric, kind="start")
    quantiles = np.linspace(0.0, 1.0, N_segments + 1)
    fine_w = np.linspace(0.0, 1.0, fine_grid)
    F_vals = fine_w.copy()
    weight_history, own_p95, round_gn = [], [], []
    status, trigger = "safety_cap", None
    slots = [(x0.copy(), f0, j0) for _ in quantiles]
    mark = every
    per_check = plateau_rule.block(rule, inner_steps)  # rounds per check of the stopping rule
    wtime, wlog = 0., []
    for _ in range(rounds):
        _t0 = time.process_time()
        current_w = np.interp(quantiles, F_vals, fine_w)
        wtime += time.process_time() - _t0
        weight_history.append(current_w.copy())
        f_coords = [None] * len(current_w)
        # slot j sits at w_j (lambda_1 = 1 - w_j): odd rounds from lambda_1 = 0 (slot N down to 0), even rounds back
        order = list(range(len(current_w)))
        if len(weight_history) % 2 == 1:
            order = order[::-1]
        for slot in order:
            w = current_w[slot]
            lam = np.array([1.0 - w, w])
            n_ = nb[0]; ll = float(L @ lam)
            scores = BF[:n_] @ lam - np.einsum("nkl,k,l->n", BG[:n_], lam, lam) / (2 * ll)
            idx = int(np.argmin(scores))
            x, f, j = BX[idx].copy(), BF[idx].copy(), BJ[idx].copy()  # Step 2 point (GD keeps no state)
            g = j.T @ lam
            for _step in range(inner_steps):
                x = x - g / float(lam @ L)
                f, j = oracle(x); steps += 1
                g = j.T @ lam
                badd(x, f, j)
            slots[slot] = (x, f, j)
            wt[0] = wtime; monitor()
            f_coords[slot] = [f[0], f[1]]  # front point: the objective values at the slot's last iterate
            if K * (steps + 1) >= mark:  # Gradient-Call checkpoint
                rec.checkpoint(nb[0], np.array([z[1] for z in slots]), np.array([z[2] for z in slots]),
                               K * (steps + 1), metric, kind="calls")
                while mark <= K * (steps + 1):
                    mark += every if mark < budget else 10 * every
        _t0 = time.process_time()
        f_coords = np.asarray(f_coords, dtype=float)
        seg_lens = np.sqrt(np.sum(np.diff(f_coords, axis=0) ** 2, axis=1))
        s_vals = np.concatenate([[0.0], np.cumsum(seg_lens)])
        if s_vals[-1] > 1e-14:
            tilde_vals = PchipInterpolator(current_w, s_vals / s_vals[-1])(fine_w)
            F_vals = (1.0 - alpha) * F_vals + alpha * tilde_vals
            F_vals = np.maximum.accumulate(F_vals)
            F_vals[0], F_vals[-1] = 0.0, 1.0
        wtime += time.process_time() - _t0; wlog.append((K * (steps + 1), wtime))
        count = K * (steps + 1)
        gn = rec.checkpoint(nb[0], np.array([z[1] for z in slots]), np.array([z[2] for z in slots]), count,
                            metric, kind="round")
        if len(weight_history) % per_check == 0:
            round_gn.append(gn)
            nxt = np.interp(quantiles, F_vals, fine_w)
            ws = weight_history[-rule["window"] * per_check:] + [nxt]
            moves = [float(np.max(np.abs(a - b))) for a, b in zip(ws[1:], ws[:-1])]
            ready = len(moves) == rule["window"] * per_check and max(moves) <= rule["weight_tol"]
            lamc = np.column_stack([1.0 - current_w, current_w])
            own = np.linalg.norm(np.einsum("nkd,nk->nd", rec.last_J, lamc), axis=1)
            own_p95.append(float(np.quantile(own, .95)))
            ready = ready and own_p95[-1] <= max(rule["own_floor"], rule["own_ratio"] * gn)
            trigger, stop = plateau_rule.update(round_gn, trigger, ready, rule)
            if stop:
                status = "plateau"
                break
        if eps[-1] in mon["first"]:
            status = "certified"
            break
        if call_cap and count >= call_cap:
            status = "call_cap"
            break
        if s_vals[-1] <= 1e-14:
            status = "zero_arc_length"
            break
    end = rec.rows[-1]
    print(f"{model['name']} SURF (GD) N={N_segments} rounds={len(weight_history)} {status} calls={end['component_gradients']} "
          f"GN={end['gn']:.5g}", flush=True)
    return rec.finish(path, np.asarray([z[0] for z in slots]), rec.last_F, None, Q=metric.gram(), extra=dict(
        status=status, rounds=len(weight_history), stop_calls=end["component_gradients"], stop_cpu=end["train_cpu"],
        stop_gn=end["gn"], weight_update_log=wlog,
        first={str(e): v for e, v in mon["first"].items()}, monitor_cpu=mon["cpu"], checks=mon["checks"]))
