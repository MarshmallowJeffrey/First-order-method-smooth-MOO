#!/usr/bin/env python
"""GRAB and the two baselines with full-gradient descent on the two-digit problem {4, 9}.

    python rebuttal/gd.py grab --eps 0.1 0.05 0.02 0.01 --device cuda
    python rebuttal/gd.py uniform --device cuda --store-dir /scratch/gd      # r = 60, 480,000 gradient calls
    python rebuttal/gd.py surf --device cuda --store-dir /scratch/gd         # N = 38, 480,000 gradient calls

The problem, the data and theta_0 are those of the paper's two-digit runs; the SVRG / Adam segments are replaced by
gradient descent on the full data.  No valid smoothness constant is known for the network, so the step 1 / L comes
from backtracking: theta+ = theta - grad / L is accepted when F(theta+) <= F(theta) - ||grad||^2 / (2 L), otherwise L
doubles and the step is tried again; after 8 accepted steps L is halved once.  Every evaluation of the objectives and
their gradients on the full data costs K = 2 gradient calls, rejected trial steps included (theta_0 is not charged);
every accepted iterate enters the bundle.

grab: Algorithm 1 with tolerance eps and no budget.
  Step 1  lambda and the exact worst-case gradient norm GN*(B) of the bundle from the exact lower envelope
          (abm/envelope.py, the lambda search of the paper's K = 2 runs).  GN*(B) <= eps: stop.  The certificate is
          thus part of the selection.
  Step 2  the bundle point with the smallest F_lambda - ||grad F_lambda||^2 / (2 L_max), L_max the largest constant
          any step has needed.  Its record is evaluated again (K gradient calls) and the step of length 1 / L_max from
          it must pass the inequality above; otherwise L_max doubles and Step 2 selects again.
  Step 3  gradient descent until ||grad F_lambda|| <= eps / 3.
uniform / surf: the paper's uniform grid (r = 60, snake order, forward and backward) and SURF (N = 38) at the paper's
  budget, with 15 gradient descent steps per visit of a grid weight / per slot and round.  Every visit starts with
  Step 2 as above; the record of the selected point comes from the store, so Step 2 costs no gradient calls, and the
  visit's other steps use the backtracking constant of its grid weight / slot.  The baselines have no tolerance: after
  the run the exact worst-case gradient norm of the bundle is computed along the run (curve.npz, not timed).

Step 2 needs every bundle point (for the baselines with its gradients) after the run has moved on: they are kept in
files in --store-dir (default: the run's folder), about 65 kB per point for grab and 194 kB for the baselines (43 GB
for a baseline run), and deleted at the end.  A run writes <out>/<grab_eps<eps> | uniform_r60 | surf_N38>/ with
summary.json and grams.npz (and curve.npz).
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from abm import config as C  # noqa: E402
from abm import methods as M  # noqa: E402
from abm.envelope import EnvelopeSelector  # noqa: E402
from abm.grid import node_index, snake_grid  # noqa: E402
from abm.model import initial_point  # noqa: E402
from abm.objective import make_problem  # noqa: E402
from abm.training import ck_step  # noqa: E402

K = 2
L_FLOOR, L_CEIL, RELAX = 1e-6, 1e15, 8
STEPS = 15                                         # gradient descent steps per visit (baselines)


def gn(v):
    return float(math.sqrt(max(float(v), 0.0)))


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)                              # written last: its presence marks a finished run


def problem_k2(device, threads):
    if threads:
        torch.set_num_threads(int(threads))
    return make_problem(C.DIGITS[K], C.RHO[K], C.mu_of(K), batch_size=C.BATCH_SIZE, sampler_seed=C.SEEDS[0],
                        n_probes=C.N_PROBES, probe_seed=C.PROBE_SEED, device=device)


class Store:
    """One float64 vector per bundle point (theta, or theta and its Jacobian), in blocks of raw files."""

    def __init__(self, width, folder, block=2048):
        self.width, self.block, self.folder = int(width), int(block), Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.buf, self.files, self.n = np.empty((self.block, self.width)), [], 0

    def append(self, v):
        self.buf[self.n % self.block] = v
        self.n += 1
        if self.n % self.block == 0:               # a full block goes to disk (and out of the page cache)
            f = self.folder / f"block_{len(self.files):05d}.bin"
            with open(f, "wb") as fh:
                self.buf.tofile(fh)
                fh.flush()
                os.fsync(fh.fileno())
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            self.files.append(f)

    def get(self, i):
        j, r = divmod(int(i), self.block)
        if j == len(self.files):
            return self.buf[r].copy()
        return np.fromfile(self.files[j], dtype=np.float64, count=self.width, offset=8 * r * self.width)

    def close(self):
        for f in self.files:
            f.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            self.folder.rmdir()


class Bundle:
    """theta_0 and every accepted iterate: Gram matrix, objective values, gradient calls, lambda, the backtracking
    constant it was made with, its grid weight / slot and the time; the store keeps theta (and J if jac)."""

    def __init__(self, store, jac):
        self.store, self.jac, self.m = store, jac, 0
        self.Q, self.F, self.calls = np.empty((4096, K, K)), np.empty((4096, K)), np.empty(4096)
        self.lam, self.L, self.node, self.wall = np.empty((4096, K)), np.empty(4096), np.empty(4096, int), np.empty(4096)

    def add(self, x, f, J, calls, lam=None, L=np.nan, node=-1, wall=np.nan):
        if self.m == self.calls.size:              # full: double the arrays
            for k in ("Q", "F", "calls", "lam", "L", "node", "wall"):
                old = getattr(self, k)
                new = np.empty((2 * len(old),) + old.shape[1:], dtype=old.dtype)
                new[:self.m] = old[:self.m]
                setattr(self, k, new)
        i = self.m
        self.Q[i], self.F[i], self.calls[i], self.L[i], self.node[i], self.wall[i] = J @ J.T, f, calls, L, node, wall
        self.lam[i] = np.nan if lam is None else lam
        self.store.append(np.concatenate([x, J.ravel()]) if self.jac else x)
        self.m += 1
        return i

    def arrays(self):
        m = self.m
        return {"gram_stack": self.Q[:m], "fvals": self.F[:m], "seg_grads": self.calls[:m], "seg_lams": self.lam[:m]}


# ---------------------------------------------------------------------------------------------------------------
#  GRAB to a tolerance
# ---------------------------------------------------------------------------------------------------------------
def run_grab(eps, out_root, *, device, threads, store_dir=None, max_calls=None):
    leg = Path(out_root) / f"grab_eps{eps:g}"
    if (leg / "summary.json").exists():
        print(f"[skip] {leg} exists", flush=True)
        return
    leg.mkdir(parents=True, exist_ok=True)
    problem = problem_k2(device, threads)
    joint = problem.joint
    st = {"calls": 0.0, "sel": 0.0, "start": 0.0, "gd": 0.0}
    t0 = time.time()

    def evaluate(y):
        """Objective values and Jacobian on the full data (K gradient calls); None if they are not finite."""
        st["calls"] += K
        f_, J_ = (np.asarray(v, dtype=float) for v in joint(y))
        return (f_, J_) if np.all(np.isfinite(f_)) and np.all(np.isfinite(J_)) else None

    def room():                                    # an optional safety limit (no certificate if it is met)
        return "call limit" if max_calls is not None and st["calls"] + K > max_calls else None

    def decreases(rec_, F_, g_norm, L_):
        return rec_ is not None and float(rec_[0] @ lam) <= F_ - g_norm * g_norm / (2.0 * L_) + 1e-12 * (1.0 + abs(F_))

    x = initial_point(K, M.INIT_SEED)
    f, J = (np.asarray(v, dtype=float) for v in joint(x))          # theta_0: not charged
    B = Bundle(Store(problem.d, Path(store_dir or leg) / f"store_{leg.name}"), jac=False)
    cur = B.add(x, f, J, 0.0)
    L = L_max = float(np.max(problem.L))
    since, outer, certified, lam = 0, 0, False, None
    sel = EnvelopeSelector()
    try:                                                            # the store is deleted however the run ends
        while True:
            t1 = time.perf_counter()                                    # Step 1
            value, lam_new = sel.solve(B.Q[:B.m])
            st["sel"] += time.perf_counter() - t1
            gn_star = gn(value)
            if gn_star <= eps:
                certified, reason = True, "certificate"
                break
            reason = room()
            if reason:
                break
            lam, outer, stop = np.asarray(lam_new, dtype=float), outer + 1, None
            t2 = time.perf_counter()                                    # Step 2
            cache = {cur: (f, J)}
            while True:
                i = int(np.argmin(B.F[:B.m] @ lam - np.einsum("ikl,k,l->i", B.Q[:B.m], lam, lam) / (2.0 * L_max)))
                xs = x if i == cur else B.store.get(i)
                if i not in cache:
                    cache[i] = evaluate(xs)                             # its record again (gradients are not stored)
                    if cache[i] is None:
                        raise FloatingPointError("non-finite values at a bundle point")
                fs, Js = cache[i]
                g = Js.T @ lam
                g_norm, F = float(np.linalg.norm(g)), float(fs @ lam)
                y = xs - g / L_max
                rec = evaluate(y)
                if decreases(rec, F, g_norm, L_max):
                    x, (f, J) = y, rec
                    cur = B.add(x, f, J, st["calls"], lam)
                    if L < L_max and outer == 1:                       # backtracking starts from the first calibration
                        L = L_max
                    break
                L_max *= 2.0
                stop = room() or ("step size" if L_max > L_CEIL else None)
                if stop:
                    break
            st["start"] += time.perf_counter() - t2
            t3 = time.perf_counter()                                    # Step 3
            while not stop:
                g = J.T @ lam
                g_norm, F = float(np.linalg.norm(g)), float(f @ lam)
                if g_norm <= eps / 3.0:
                    break
                stop = room()
                if stop:
                    break
                if since >= RELAX:
                    L, since = max(L / 2.0, L_FLOOR), 0
                while True:
                    y = x - g / L
                    rec = evaluate(y)
                    if decreases(rec, F, g_norm, L):
                        break
                    L, since = 2.0 * L, 0
                    stop = room() or ("step size" if L > L_CEIL else None)
                    if stop:
                        break
                if stop:
                    break
                L_max = max(L_max, L)
                x, (f, J) = y, rec
                cur = B.add(x, f, J, st["calls"], lam)
                since += 1
            st["gd"] += time.perf_counter() - t3
            if stop:
                reason = stop
                break
        wall = time.time() - t0
    finally:
        B.store.close()
    if not certified:
        gn_star = gn(sel.solve(B.Q[:B.m])[0])
    np.savez_compressed(leg / "grams.npz", **B.arrays())
    write_json(leg / "summary.json", {
        "K": K, "digits": list(C.DIGITS[K]), "method": "grab_gd", "eps": eps, "inner_tolerance": eps / 3.0,
        "n": problem.n, "d": problem.d, "device": problem.device_description,
        "certified": certified, "stop_reason": reason, "gn_star_final": gn_star, "outer_iterations": outer,
        "bundle_points": B.m, "gradient_calls": st["calls"], "L_max": L_max,
        "seconds": {"wall": wall, "selection": st["sel"], "starting_points": st["start"], "gradient_descent": st["gd"],
                    "other": wall - st["sel"] - st["start"] - st["gd"]}})
    print(f"[{leg.name}] {'certified' if certified else 'NOT certified (' + reason + ')'}: GN* {gn_star:.4e} after "
          f"{outer} outer iterations, {B.m:,} bundle points, {st['calls']:,.0f} gradient calls, {wall:.1f}s "
          f"(selection {st['sel']:.2f}s) -> {leg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------
#  the baselines, every visit starting with Step 2
# ---------------------------------------------------------------------------------------------------------------
class Run:
    """Problem, meter, bundle and checkpoints of a baseline run, its backtracking step and Step 2."""

    def __init__(self, budget, device, threads, store):
        self.problem = problem_k2(device, threads)
        self.budget, self.calls, self.d = float(budget), 0.0, self.problem.d
        self.x0 = initial_point(K, M.INIT_SEED)
        self.f0, self.J0 = (np.asarray(v, dtype=float) for v in self.problem.joint(self.x0))   # not charged
        self.B = Bundle(Store((K + 1) * self.d, store), jac=True)
        self.ck_grads, self.ck_wall, self.ck_m, self._ck = [0.0], [0.0], [1], 0.0
        self.L_max = float(np.max(self.problem.L))  # the largest constant any step has needed
        self.t0 = time.time()
        self.add(self.f0, self.J0, None, -1, self.x0, self.L_max)

    def add(self, f, J, lam, node, x, L):
        self.B.add(x, f, J, self.calls, lam, L, node, time.time() - self.t0)
        if self.calls - self._ck >= ck_step(self._ck, C.SCHEDULE[K]):      # the checkpoints of the paper's runs
            self._ck = self.calls
            self.ck_grads.append(self.calls)
            self.ck_wall.append(time.time() - self.t0)
            self.ck_m.append(self.B.m)

    def room(self):
        return self.calls + K <= self.budget + 1e-9

    def trial(self, y, lam, F, g_norm, L):
        """The point y (K gradient calls): (y, f, J) if it passes the decrease inequality with constant L, else None."""
        self.calls += K
        fy, Jy = (np.asarray(v, dtype=float) for v in self.problem.joint(y))
        ok = np.all(np.isfinite(fy)) and np.all(np.isfinite(Jy)) and \
            float(fy @ lam) <= F - g_norm * g_norm / (2.0 * L) + 1e-12 * (1.0 + abs(F))
        return (y, fy, Jy) if ok else None

    def step(self, point, lam, state):
        """One backtracking step from point = (x, f, J) with the constant state["L"] of its grid weight / slot."""
        x, f, J = point
        g = J.T @ lam
        g_norm, F = float(np.linalg.norm(g)), float(f @ lam)
        if state["since"] >= RELAX:
            state["L"], state["since"] = max(state["L"] / 2.0, L_FLOOR), 0
        while self.room() and state["L"] <= L_CEIL:
            new = self.trial(x - g / state["L"], lam, F, g_norm, state["L"])
            if new is not None:
                state["since"] += 1
                return new
            state["L"] *= 2.0
            state["since"] = 0
        return None

    def first_step(self, lam):
        """Step 2 and the step of length 1 / L_max from the selected point: (new point, the point's bundle index,
        L_max), or None when the budget is used up."""
        B, d = self.B, self.d
        while self.room() and self.L_max <= L_CEIL:
            i = int(np.argmin(B.F[:B.m] @ lam - np.einsum("ikl,k,l->i", B.Q[:B.m], lam, lam) / (2.0 * self.L_max)))
            v = B.store.get(i)
            x, J = v[:d].copy(), v[d:].reshape(K, d).copy()
            g = J.T @ lam
            g_norm, F = float(np.linalg.norm(g)), float(B.F[i] @ lam)
            new = self.trial(x - g / self.L_max, lam, F, g_norm, self.L_max)
            if new is not None:
                return new, i, self.L_max
            self.L_max *= 2.0
        return None


def run_baseline(method, out_root, *, device, threads, store_dir=None, budget=C.BUDGET, steps=STEPS):
    param = C.BEST[K][method]                                       # r = 60 / N = 38
    leg = Path(out_root) / (f"uniform_r{param}" if method == "uniform" else f"surf_N{param}")
    if (leg / "summary.json").exists():
        print(f"[skip] {leg} exists", flush=True)
        return
    leg.mkdir(parents=True, exist_ok=True)
    run = Run(budget, device, threads, Path(store_dir or leg) / f"store_{leg.name}")
    point, state, visits = [None] * (param + 1), [None] * (param + 1), []

    def accept(k, new, lam):
        run.L_max = max(run.L_max, state[k]["L"])
        point[k] = new
        run.add(new[1], new[2], lam, k, new[0], state[k]["L"])

    def visit(k, lam):
        """One visit of grid weight / slot k; False when the budget is used up."""
        calls0 = run.calls
        got = run.first_step(lam)
        if got is None:
            return False
        new, i0, l_step = got
        if state[k] is None:                       # first visit: the constant stored with the point (theta_0: none)
            state[k] = {"L": float(l_step if i0 == 0 else run.B.L[i0]), "since": 0}
        visits.append((k, calls0))
        accept(k, new, lam)
        for _ in range(steps - 1):
            new = run.step(point[k], lam, state[k])
            if new is None:
                return False
            accept(k, new, lam)
        return True

    info = {}
    try:                                       # the store is deleted however the run ends
        if method == "uniform":                       # the snake order of abm.methods.run_uniform
            grid = snake_grid(K, param)
            for v in itertools.count():
                k = node_index(v, len(grid))
                if not visit(k, grid[k]):
                    break
        else:                                          # SURF: slots, their order and the update of Phi of abm.methods
            wgrid = np.linspace(0.0, 1.0, M.PHI_GRID_POINTS)
            phi, quantiles = wgrid.copy(), np.arange(param + 1) / float(param)
            rounds, stop, decision = 0, False, 0.0
            while not stop:
                t = time.perf_counter()
                w_nodes = M.surf_place(phi, quantiles, wgrid)
                decision += time.perf_counter() - t
                for j in range(param + 1):
                    w = float(w_nodes[j])
                    if not visit(j, np.array([w, 1.0 - w])):
                        stop = True
                        break
                if not stop:
                    rounds += 1
                    t = time.perf_counter()
                    phi = M.surf_update_phi(w_nodes, np.asarray([p[1] for p in point], dtype=float), phi, wgrid,
                                            M.SURF_ALPHA)
                    decision += time.perf_counter() - t
            info = {"slots": param + 1, "rounds": rounds, "decision_seconds": decision}
        wall = time.time() - run.t0
    finally:
        run.B.store.close()
    B, m = run.B, run.B.m
    run.ck_grads.append(run.calls)                                  # final checkpoint
    run.ck_wall.append(wall)
    run.ck_m.append(m)
    np.savez_compressed(leg / "grams.npz", **B.arrays(), seg_node=B.node[:m], seg_wall=B.wall[:m], seg_L=B.L[:m],
                        visit_node=np.asarray([k for k, _ in visits], dtype=np.int64),
                        visit_calls=np.asarray([c for _, c in visits], dtype=float))
    sizes = np.asarray(sorted(set([1, m] + run.ck_m + list(range(25, m, 25)))))
    sel = EnvelopeSelector()                       # GN*(B) along the run, after it (not timed)
    curve = np.asarray([gn(sel.solve(B.Q[:s])[0]) for s in sizes])
    np.savez_compressed(leg / "curve.npz", curve_m=sizes, curve_calls=B.calls[sizes - 1], curve_wall=B.wall[sizes - 1],
                        curve_gn=curve)
    write_json(leg / "summary.json", {
        "K": K, "digits": list(C.DIGITS[K]), "method": f"{method}_gd", "param": param, "budget": float(budget),
        "steps_per_visit": steps, "start": "step2", "n": run.problem.n, "d": run.d,
        "device": run.problem.device_description, "gradient_calls": run.calls, "bundle_points": m, "visits": len(visits),
        "wall_seconds": wall, "gn_star_final": float(curve[-1]), "L_max": run.L_max,
        "ck_grads": run.ck_grads, "ck_wall": run.ck_wall, "ck_m": run.ck_m, **info})
    print(f"[{leg.name}] {m:,} bundle points, {run.calls:,.0f} gradient calls, {wall:.0f}s; GN* at the end "
          f"{curve[-1]:.4e} -> {leg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=("grab", "uniform", "surf"))
    ap.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.05, 0.02, 0.01], help="grab: tolerances")
    ap.add_argument("--budget", type=float, default=C.BUDGET, help="baselines: gradient calls")
    ap.add_argument("--max-calls", type=float, default=None, help="grab: a safety limit (no certificate if met)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    ap.add_argument("--store-dir", default=None, help="folder for the stored bundle points (default: the run's)")
    ap.add_argument("--out", default=str(ROOT / "runs_rebuttal" / "gd"))
    a = ap.parse_args()
    if a.method == "grab":
        for eps in a.eps:
            run_grab(eps, a.out, device=a.device, threads=a.threads, store_dir=a.store_dir, max_calls=a.max_calls)
    else:
        run_baseline(a.method, a.out, device=a.device, threads=a.threads, store_dir=a.store_dir, budget=a.budget)


if __name__ == "__main__":
    main()
