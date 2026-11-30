#!/usr/bin/env python
"""Ablation of the starting rule: how much of GRAB's gain comes from the adaptive choice of the weights, and how much
from its warm start (MNIST).

    python rebuttal/start_rule.py --K 2 --device cuda          # the five variants below, seeds 41, 42, 43
    python rebuttal/start_rule.py --K 3 --device cuda          # uniform_random, uniform_warm, grab
    python rebuttal/start_rule.py --K 2 --variants surf_warm --seeds 41 --device cuda

Every variant is the paper's run (abm.experiment.run_leg: the problem, theta_0, the sampling seed, 5 SVRG / Adam
segments per solve with Adam(1e-3, beta2 = 0.9), 480,000 gradient calls, every segment end point in the bundle) of
the paper's best uniform grid (r = 60 for K = 2, r = 24 for K = 3), its best SURF (N = 38; K = 2 only) or GRAB, with
one change: where a solve starts.  A solve is the segments at one weight: one visit of a grid node, one slot of SURF
in one round, one decision of GRAB.

  uniform_random  every solve starts from a new random initialization: the network's initialization
  surf_random     (abm.model.initial_point: Gaussian weights) with a seed of its own, the seeds drawn from
                  numpy.random.RandomState(2000 + sampling seed).  The point is evaluated on the full data (K gradient
                  calls, charged), enters the bundle, and the solve's Adam state is cleared.
  uniform_warm    GRAB's warm start: the weights of the paper's grid in its order (abm.methods.run_uniform: snake
  surf_warm       order, forward and backward) or SURF's slots, weights and update of Phi, but every solve starts from
                  the last accepted point of the run, with one Adam state, cleared when the weight changes (as in
                  abm.methods.run_adaptive).
  grab            GRAB with its own warm start: the paper's run.

How: run_leg with abm's function of the method replaced by uniform_random / surf_run below, or with GRAB's lambda
search replaced by GridOrder (uniform_warm); no file of abm/ is changed.  K = 2: rebuttal/make_tables.py computes the
exact worst-case gradient norm of the bundle after 48,000 / 120,000 / 240,000 / 480,000 gradient calls from
grams.npz.  K = 3: run_leg audits the last checkpoint only, and the certified worst-case gradient norm of the bundle
after each of these budgets (abm/certify.py) is written to certify_budgets.json.
A run writes <out>/k<K>/<variant>_seed<seed>/ with summary.json and grams.npz (the format of scripts/run.py).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from abm import config as C  # noqa: E402
from abm import experiment as E  # noqa: E402
from abm import methods as M  # noqa: E402
from abm.certify import certify_k3  # noqa: E402
from abm.grid import node_index, snake_grid  # noqa: E402
from abm.meter import CERT_GAP, CERT_TIME_LIMIT, audit_k3_certified  # noqa: E402
from abm.model import initial_point  # noqa: E402
from abm.training import MAX_RETRIES, RunRecord, check_finite  # noqa: E402

VARIANTS = {2: ("uniform_random", "uniform_warm", "surf_random", "surf_warm", "grab"),
            3: ("uniform_random", "uniform_warm", "grab")}
BUDGETS = (48_000.0, 120_000.0, 240_000.0, 480_000.0)


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


class RandomStarts:
    """The random initializations of one run: abm.model.initial_point with seeds from RandomState(init_seed)."""

    def __init__(self, init_seed):
        self.rng = np.random.RandomState(int(init_seed))

    @staticmethod
    def room(rec, epoch_len, batch):
        """The start (K gradient calls) and one segment fit into the budget."""
        b = rec.budget
        upper = epoch_len * 2.0 * batch * b.K / float(b.n) + b.K
        return b.spent() + b.K + upper <= b.limit + 1e-9

    def start(self, problem, rec, lam):
        """A new random initialization, evaluated on the full data and added to the bundle."""
        x = initial_point(problem.K, int(self.rng.randint(2 ** 31 - 1)))
        f, J = check_finite(*problem.joint(x))
        rec.add(f, J, lam)
        rec.checkpoint_if_due()
        return x, f, J


def uniform_random(problem, step_rule, budget, schedule, r, s=5, *, init_seed):
    """abm.methods.run_uniform where every visit of a node starts from a new random initialization."""
    starts = RandomStarts(init_seed)
    name, params = step_rule
    batch, epoch_len = problem.stoch.batch_size, M._epoch_len(problem)
    grid = snake_grid(problem.K, r)
    rec = RunRecord(problem, initial_point(problem.K, M.INIT_SEED), budget, schedule)
    steppers = [M.make_stepper(name, problem.d, params) for _ in range(len(grid))]
    L_scale, visit = 1.0, 0
    rec.start_clock()
    while rec.budget.allows_segment(epoch_len, batch):
        k = node_index(visit, len(grid))
        visit += 1
        lam = grid[k]
        L_lam = float(lam @ problem.L)
        st = steppers[k]
        if not starts.room(rec, epoch_len, batch):
            break
        point = starts.start(problem, rec, lam)
        st.on_lambda_change(lam, L_lam, L_scale)                    # Adam cleared, alpha reset
        retries = done = 0
        for _ in range(s):
            if not rec.budget.allows_segment(epoch_len, batch):
                break
            done += 1
            y, f_y, J_y, accepted = M.run_segment(problem, st, point, lam, L_lam, L_scale, epoch_len)
            rec.add(f_y, J_y, lam)
            if accepted:
                point, retries = (y, f_y, J_y), 0
            else:
                L_scale *= 2.0
                rec.rejections += 1
                retries += 1
                if retries > MAX_RETRIES:                           # the 5th rejection in a row is accepted
                    point, retries = (y, f_y, J_y), 0
            st.on_segment_result(accepted, L_lam, L_scale)
            rec.checkpoint_if_due()
        if done < s:
            break
    rec.finish()
    return rec


def surf_run(problem, step_rule, budget, schedule, N, segments_per_slot=5, alpha=M.SURF_ALPHA, *, start,
             init_seed=None):
    """abm.methods.run_surf where every solve (one slot in one round) starts from a new random initialization (start
    "random"; every slot keeps its own Adam state, cleared at every solve) or from the last accepted point of the run
    (start "warm"; one Adam state, cleared when the weight changes)."""
    warm = start == "warm"
    starts = None if warm else RandomStarts(init_seed)
    name, params = step_rule
    batch, epoch_len = problem.stoch.batch_size, M._epoch_len(problem)
    x0 = initial_point(2, M.INIT_SEED)
    rec = RunRecord(problem, x0, budget, schedule)
    steppers = [M.make_stepper(name, problem.d, params) for _ in range(1 if warm else N + 1)]
    slot = [(x0.copy(), np.asarray(rec.f0, dtype=float), rec.J0) for _ in range(N + 1)]
    chain, prev_lam, retries = slot[0], None, [0] * (N + 1)
    wgrid = np.linspace(0.0, 1.0, M.PHI_GRID_POINTS)
    phi, quantiles = wgrid.copy(), np.arange(N + 1) / float(N)
    L_scale, rounds, stopped = 1.0, 0, False
    rec.start_clock()
    while not stopped:
        t_dec = time.time()
        w_nodes = M.surf_place(phi, quantiles, wgrid)
        rec.decision_seconds += time.time() - t_dec
        full_round = True
        for j in range(N + 1):
            for seg in range(segments_per_slot):
                if not rec.budget.allows_segment(epoch_len, batch):
                    stopped, full_round = True, False
                    break
                w = float(w_nodes[j])
                lam = np.array([w, 1.0 - w])
                L_lam = float(lam @ problem.L)
                st = steppers[0 if warm else j]
                if seg == 0 and warm:                               # the start of a solve
                    slot[j], retries[j] = chain, 0
                    if M.lambda_changed(lam, prev_lam, None):
                        st.on_lambda_change(lam, L_lam, L_scale)
                    prev_lam = lam
                elif seg == 0:
                    if not starts.room(rec, epoch_len, batch):
                        stopped, full_round = True, False
                        break
                    slot[j], retries[j] = starts.start(problem, rec, lam), 0
                    st.on_lambda_change(lam, L_lam, L_scale)
                y, f_y, J_y, accepted = M.run_segment(problem, st, slot[j], lam, L_lam, L_scale, epoch_len)
                rec.add(f_y, J_y, lam)
                if accepted:
                    slot[j], retries[j] = (y, f_y, J_y), 0
                    chain = slot[j]
                else:
                    L_scale *= 2.0
                    rec.rejections += 1
                    retries[j] += 1
                    if retries[j] > MAX_RETRIES:
                        slot[j], retries[j] = (y, f_y, J_y), 0
                        chain = slot[j]
                st.on_segment_result(accepted, L_lam, L_scale)
                rec.checkpoint_if_due()
            if stopped:
                break
        if full_round:
            rounds += 1
            t_dec = time.time()
            phi = M.surf_update_phi(w_nodes, np.asarray([sl[1] for sl in slot], dtype=float), phi, wgrid, alpha)
            rec.decision_seconds += time.time() - t_dec
    rec.finish()
    rec.surf_rounds = rounds
    return rec


class GridOrder:
    """Stands in for GRAB's lambda search in abm.methods.run_adaptive: the next node of the paper's snake grid of
    resolution r, in the order of abm.methods.run_uniform; the bundle is not read.  stats, lp and cfg are read by
    run_adaptive after its loop for K = 3."""

    def __init__(self, K, r):
        self.grid, self.visit = snake_grid(K, int(r)), 0
        self.stats, self.lp, self.cfg = {"selector": "grid_order"}, None, types.SimpleNamespace(lp=None)

    def solve(self, grams):
        k = node_index(self.visit, len(self.grid))
        self.visit += 1
        return None, self.grid[k]


def audit_final_only(Ms, ck_m, gap=CERT_GAP, time_limit=CERT_TIME_LIMIT):
    """run_leg's K = 3 audit, at the last checkpoint only (the others: NaN)."""
    lo, up, lams, cert = audit_k3_certified(Ms, [ck_m[-1]], gap=gap, time_limit=time_limit)
    n, nan = len(ck_m) - 1, float("nan")
    return [nan] * n + list(lo), [nan] * n + list(up), [None] * n + list(lams), [True] * n + list(cert)


def certify_budgets(leg):
    """K = 3: the certified worst-case gradient norm of the bundle after each budget B (all points with at most B
    gradient calls), the maximizer of one budget seeding the next."""
    z = np.load(leg / "grams.npz")
    Q, c = np.asarray(z["gram_stack"], dtype=float), np.asarray(z["seg_grads"], dtype=float)
    rows, lam = [], None
    for B in BUDGETS:
        if c[-1] < B - 200.0:                                       # the run did not get there
            rows.append({"budget": B, "m": None})
            continue
        m = int(np.searchsorted(c, B, side="right"))
        r = certify_k3(Q[:m], gap=CERT_GAP, lam0=lam, time_limit=CERT_TIME_LIMIT)
        lam = r["lam"]
        rows.append({"budget": B, "m": m, "calls": float(c[m - 1]), "lower_gn": math.sqrt(max(float(r["lower"]), 0.0)),
                     "upper_gn": math.sqrt(max(float(r["upper"]), 0.0)), "certified": bool(r["certified"]),
                     "seconds": float(r["seconds"])})
    write_json(leg / "certify_budgets.json", {"gap": CERT_GAP, "rows": rows})
    print(f"[{leg.name}] certified worst-case gradient norm: " +
          ", ".join(f"{r['budget']:,.0f} calls {r['upper_gn']:.4e}" for r in rows if r["m"]), flush=True)


def run(K, variant, seed, out_root, *, budget, device, threads):
    leg = Path(out_root) / f"k{K}" / f"{variant}_seed{seed}"
    if (leg / ("certify_budgets.json" if K == 3 else "summary.json")).exists():
        print(f"[skip] {leg} exists", flush=True)
        return
    if not (leg / "summary.json").exists():
        r, N, init_seed = C.BEST[K]["uniform"], C.BEST[K].get("surf"), 2000 + int(seed)
        kw = dict(budget=budget, device=device, threads=threads)
        with contextlib.ExitStack() as stack:
            if K == 3:
                stack.enter_context(patched(E, "audit_k3_certified", audit_final_only))
            if variant == "uniform_random":
                stack.enter_context(patched(E, "run_uniform", functools.partial(uniform_random, init_seed=init_seed)))
                sm = E.run_leg(K, "uniform", r, seed, leg, **kw)
            elif variant in ("surf_random", "surf_warm"):
                stack.enter_context(patched(E, "run_surf", functools.partial(surf_run, start=variant[5:],
                                                                             init_seed=init_seed)))
                sm = E.run_leg(K, "surf", N, seed, leg, **kw)
            else:
                if variant == "uniform_warm" and K == 2:
                    stack.enter_context(patched(M, "EnvelopeSelector", lambda: GridOrder(2, r)))
                elif variant == "uniform_warm":
                    stack.enter_context(patched(M, "CCPCGSelector", lambda K_, config=None: GridOrder(3, r)))
                sm = E.run_leg(K, "adaptive", None, seed, leg, **kw)
        write_json(leg / "summary.json", dict(sm, variant=variant))
    if K == 3:
        certify_budgets(leg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--K", type=int, choices=(2, 3), required=True)
    ap.add_argument("--variants", nargs="+", default=None, help="default: all of this K")
    ap.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    ap.add_argument("--budget", type=float, default=C.BUDGET, help="gradient calls")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    ap.add_argument("--out", default=str(ROOT / "runs_rebuttal" / "start_rule"))
    a = ap.parse_args()
    variants = a.variants or VARIANTS[a.K]
    if any(v not in VARIANTS[a.K] for v in variants):
        ap.error(f"variants for K = {a.K}: {', '.join(VARIANTS[a.K])}")
    for seed in a.seeds:
        for variant in variants:
            run(a.K, variant, seed, a.out, budget=a.budget, device=a.device, threads=a.threads)


if __name__ == "__main__":
    main()
