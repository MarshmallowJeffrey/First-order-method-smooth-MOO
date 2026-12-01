"""SURF as mogym.surf with a cumulative bundle, optional Step 2 starts, random first starts and a call cap.
  bundle    'block5': the best of every 5 steps;  'all': every iterate.
  step2     True: every slot solve starts from the Step 2 point over the bundle.
  sigma     > 0: slot i first starts from a draw of N(0, sigma^2 I).
  call_cap  stop at the end of the round that reaches this many Gradient Calls (0: no cap).
"""
import copy

import numpy as np
from scipy.interpolate import PchipInterpolator

from mogym import config as _config
from mogym import plateau as plateau_rule
from mogym.adam import Adam
from mogym.oracle import Oracle
from mogym.recorder import Recorder
from mogym.uniform import BundleMetric


def surf(model, N_segments, path, *, rounds, inner_steps, inner_lr, every, budget, rule, state_tol, alpha=0.3,
         fine_grid=2001, run_spec=None, bundle="block5", step2=False, sigma=0.0, call_cap=0):
    if model["K"] != 2:
        raise ValueError("SURF Algorithm 1 is defined for K=2")
    K, d = model["K"], model["d"]
    oracle = Oracle(model)
    rec = Recorder(oracle, dict(method="SURF", N_segments=N_segments, rounds=rounds, alpha=alpha, inner_steps=inner_steps,
                                inner_lr=inner_lr, fine_grid=fine_grid, plateau_rule=rule, state_tol=state_tol,
                                checkpoint_every=every, checkpoint_budget=budget,
                                variant=dict(bundle=bundle, step2=step2, sigma=sigma, call_cap=call_cap)),
                   model=model, run_spec=run_spec)
    steps = 0
    x0 = np.zeros(d)
    f0, j0 = oracle(x0)  # theta_0: evaluated once, counted (K), inside the training time
    metric = BundleMetric(K, None); nb = [0]
    BX = np.empty((256, d)); BF = np.empty((256, K)); BJ = np.empty((256, K, d)); BG = np.empty((256, K, K)); BO = np.empty(256, dtype=int)

    def badd(x_, f_, j_, owner):  # append to the cumulative bundle (metric and the store used by Step 2)
        nonlocal BX, BF, BJ, BG, BO
        n_ = nb[0]
        if n_ == len(BX):
            BX = np.concatenate([BX, np.empty_like(BX)]); BF = np.concatenate([BF, np.empty_like(BF)])
            BJ = np.concatenate([BJ, np.empty_like(BJ)]); BG = np.concatenate([BG, np.empty_like(BG)]); BO = np.concatenate([BO, np.empty_like(BO)])
        BX[n_], BF[n_], BJ[n_], BG[n_], BO[n_] = x_, f_, j_, j_ @ j_.T, owner
        metric.add(j_); nb[0] += 1
    badd(x0, f0, j0, -1)
    Lk = np.asarray(_config.smoothness(model["name"]), float)
    rec.checkpoint(1, f0[None], j0[None], K, metric, kind="start")
    quantiles = np.linspace(0.0, 1.0, N_segments + 1)
    fine_w = np.linspace(0.0, 1.0, fine_grid)
    F_vals = fine_w.copy()
    weight_history, own_p95, round_gn = [], [], []
    status, trigger = "safety_cap", None
    slots = [(x0.copy(), f0, j0) for _ in quantiles]
    if sigma > 0:
        rng_init = np.random.default_rng(0); slots = []
        for _ in quantiles:
            z = rng_init.normal(scale=sigma, size=d); fz, jz = oracle(z); steps += 1; slots.append((z, fz, jz))
    slot_opts, slot_w = [None] * len(quantiles), [None] * len(quantiles)
    mark = every
    per_check = plateau_rule.block(rule, inner_steps)  # rounds per check of the stopping rule
    for _ in range(rounds):
        current_w = np.interp(quantiles, F_vals, fine_w)
        weight_history.append(current_w.copy())
        f_coords = []
        for slot, w in enumerate(current_w):
            lam = np.array([1.0 - w, w])
            first = sigma > 0 and slot_opts[slot] is None and not step2
            if step2:  # Step 2 over the cumulative bundle, with the continuation rule
                n_ = nb[0]; ll = float(Lk @ lam)
                scores = BF[:n_] @ lam - np.einsum("nkl,k,l->n", BG[:n_], lam, lam) / (2 * ll)
                idx = int(np.argmin(scores)); owner = int(BO[idx])
                if owner >= 0 and slot_opts[owner] is not None and abs(w - slot_w[owner]) <= state_tol:
                    xo, fo, jo = slots[owner]  # resume the owner's trajectory (a copy if it is another slot's)
                    x, f, j = xo.copy(), fo, jo
                    opt = slot_opts[owner] if owner == slot else copy.deepcopy(slot_opts[owner])
                else:
                    x, f, j = BX[idx].copy(), BF[idx].copy(), BJ[idx].copy()  # a new trajectory at theta_0^(t)
                    opt = Adam(d, inner_lr)
            else:
                x, f, j = slots[slot]
                if slot_opts[slot] is not None and abs(w - slot_w[slot]) <= state_tol:
                    opt = slot_opts[slot]
                else:
                    opt = Adam(d, inner_lr)
            g = j.T @ lam
            slot_opts[slot], slot_w[slot] = opt, float(w)
            ret5 = (float(g @ g), j, x.copy(), f) if first else None  # the evaluated random start is the first of the five
            for step_i in range(1 if first else 0, inner_steps):
                x = opt.step(x, g)
                f, j = oracle(x); steps += 1
                g = j.T @ lam
                gsq = float(g @ g)
                if bundle == "all":
                    badd(x, f, j, slot)
                else:  # best iterate of every 5 steps
                    blk = ret5 if (step_i % 5) and ret5 is not None else None
                    ret5 = (gsq, j, x.copy(), f) if blk is None or gsq < blk[0] else blk
                    if step_i % 5 == 4:
                        badd(ret5[2], ret5[3], ret5[1], slot); ret5 = None
            slots[slot] = (x, f, j)
            f_coords.append([f[0], f[1]])  # front point: the objective values at the slot's last iterate
            if K * (steps + 1) >= mark:  # Gradient-Call checkpoint
                rec.checkpoint(nb[0], np.array([z[1] for z in slots]), np.array([z[2] for z in slots]),
                               K * (steps + 1), metric, kind="calls")
                while mark <= K * (steps + 1):
                    mark += every if mark < budget else 10 * every
        f_coords = np.asarray(f_coords, dtype=float)
        seg_lens = np.sqrt(np.sum(np.diff(f_coords, axis=0) ** 2, axis=1))
        s_vals = np.concatenate([[0.0], np.cumsum(seg_lens)])
        if s_vals[-1] > 1e-14:
            tilde_vals = PchipInterpolator(current_w, s_vals / s_vals[-1])(fine_w)
            F_vals = (1.0 - alpha) * F_vals + alpha * tilde_vals
            F_vals = np.maximum.accumulate(F_vals)
            F_vals[0], F_vals[-1] = 0.0, 1.0
        count = K * (steps + 1)
        gn = rec.checkpoint(nb[0], np.array([z[1] for z in slots]), np.array([z[2] for z in slots]), count,
                            metric, kind="round")
        if len(weight_history) % per_check == 0:
            round_gn.append(gn)
            nxt = np.interp(quantiles, F_vals, fine_w)
            ws = weight_history[-rule["window"] * per_check:] + [nxt]
            moves = [float(np.max(np.abs(a - b))) for a, b in zip(ws[1:], ws[:-1])]
            ready = len(moves) == rule["window"] * per_check and max(moves) <= rule["weight_tol"]
            lam = np.column_stack([1.0 - current_w, current_w])
            own = np.linalg.norm(np.einsum("nkd,nk->nd", rec.last_J, lam), axis=1)
            own_p95.append(float(np.quantile(own, .95)))
            ready = ready and own_p95[-1] <= max(rule["own_floor"], rule["own_ratio"] * gn)
            trigger, stop = plateau_rule.update(round_gn, trigger, ready, rule)
            if stop:
                status = "plateau"
                break
        if call_cap and count >= call_cap:
            status = "call_cap"
            break
        if s_vals[-1] <= 1e-14:  # degenerate front (as in the SURF notebooks)
            status = "zero_arc_length"
            break
    end = rec.rows[-1]
    print(f"{model['name']} SURF N={N_segments} rounds={len(weight_history)} {status} calls={end['component_gradients']} "
          f"GN={end['gn']:.5g}", flush=True)
    return rec.finish(path, np.asarray([z[0] for z in slots]), rec.last_F, None, Q=metric.gram(), extra=dict(
        status=status, rounds=len(weight_history), stop_calls=end["component_gradients"], stop_cpu=end["train_cpu"],
        stop_gn=end["gn"], own_gradient_p95_history=own_p95))
