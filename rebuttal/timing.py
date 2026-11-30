#!/usr/bin/env python
"""Where the time of a run goes, and what a certificate costs (MNIST).

    python rebuttal/timing.py grab --K 2 --device cuda               # the paper's GRAB runs with timers
    python rebuttal/timing.py grab --K 3 --device cuda
    python rebuttal/timing.py uniform --K 3 --device cuda            # the paper's best uniform grid (r = 24), timed
    python rebuttal/timing.py certify runs_rebuttal/timing/k*/*      # certificates of the saved bundles, one CPU thread
    python rebuttal/timing.py grab --K 2 --hidden 960 --budget 10000 --seeds 41 --device cuda --out runs_rebuttal/scale

grab / uniform: the paper's run, i.e. the call of abm.methods.run_adaptive / run_uniform made by
abm.experiment.run_leg, with the same settings, and with timers attached from outside.  No line of abm/ is changed
and the bundle is the paper's point for point.  The timers are
  selection   every call of GRAB's lambda search (EnvelopeSelector.solve for K = 2, CCPCGSelector.solve for K = 3);
  segments    every SVRG / Adam segment (abm.training.run_segment), and inside it the exact evaluation of the
              objectives and their gradients on the full data at the segment's end point (problem.joint);
  bundle      RunRecord.add: the Gram matrix of the new point and the bookkeeping.
At every checkpoint of the run (config.SCHEDULE) the cumulative times, the bundle size and the bundle's bytes are
stored.  A bundle point is (K + 1)^2 float64 numbers: its Gram matrix, objective values, lambda and gradient calls.
--hidden H sets the width of the dense layer of the network (the paper: 96), so d = 64 * 26 + 65 H + (H + 1) K; with
--budget 10000 this gives the scaling runs.  A run writes <out>/k<K>/<name>_seed<seed>/ with summary.json, grams.npz
(the format of scripts/run.py) and profile.npz (one entry per checkpoint).

certify: the worst-case gradient norm of a saved bundle at every checkpoint of its run, on one CPU thread, written to
certify.json in the run's folder.  K = 3: the certified interval of abm/certify.py (relative gap 1e-3 of the squared
value), each checkpoint seeded with the maximizer of the one before, as in the paper's audit.  K = 2: the exact lower
envelope of abm/envelope.py, built from scratch at every checkpoint.
"""

from __future__ import annotations

import os
import sys

if sys.argv[1:2] == ["certify"]:                       # certificates are timed on one CPU thread
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TIMERS = ("sel", "seg", "joint", "add", "prof")


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)                                   # written last: its presence marks a finished run


class Prof:
    """Cumulative timers of one run ("prof": the time spent here) and one row per checkpoint."""

    def __init__(self, cuda):
        self.t = dict.fromkeys(TIMERS, 0.0)
        self.n_joint, self.in_segment, self.cuda, self.rows = 0, False, cuda, []

    def snapshot(self, rec, wall):
        t0 = time.perf_counter()
        row = {"m": len(rec.grams), "grads": float(rec.budget.spent()), "wall": float(wall), "n_joint": self.n_joint,
               "bundle_bytes": len(rec.grams) * (rec.K + 1) ** 2 * 8}
        row.update({f"t_{k}": v for k, v in self.t.items()})
        if self.cuda:
            import torch
            row["gpu_peak"] = float(torch.cuda.max_memory_allocated())
        self.rows.append(row)
        self.t["prof"] += time.perf_counter() - t0


def attach(prof, problem):
    """Timers on abm's two lambda searches, on the segment and on the run record (names in abm, restored by the
    returned function), and on this problem's exact evaluation.  They change nothing in the run."""
    from abm import methods as M
    from abm.ccp_cg import CCPCGSelector
    from abm.envelope import EnvelopeSelector
    saved = {"env": EnvelopeSelector.solve, "cg": CCPCGSelector.solve, "seg": M.run_segment, "rec": M.RunRecord}
    joint = problem.joint

    def timed_solve(orig):
        def solve(self, grams, *args, **kwargs):
            t0 = time.perf_counter()
            try:
                return orig(self, grams, *args, **kwargs)
            finally:
                prof.t["sel"] += time.perf_counter() - t0
        return solve

    def run_segment(*args):
        prof.in_segment = True
        t0 = time.perf_counter()
        try:
            return saved["seg"](*args)
        finally:
            prof.t["seg"] += time.perf_counter() - t0
            prof.in_segment = False

    def timed_joint(theta):
        if not prof.in_segment:                         # theta_0, before the clock starts
            return joint(theta)
        t0 = time.perf_counter()
        try:
            return joint(theta)
        finally:
            prof.t["joint"] += time.perf_counter() - t0
            prof.n_joint += 1

    class Record(saved["rec"]):
        def start_clock(self):
            super().start_clock()
            prof.snapshot(self, 0.0)                    # checkpoint 0: the bundle is {theta_0}

        def add(self, f_y, J_y, lam):
            t0 = time.perf_counter()
            super().add(f_y, J_y, lam)
            prof.t["add"] += time.perf_counter() - t0

        def checkpoint_if_due(self):
            n = len(self.ck_m)
            super().checkpoint_if_due()
            if len(self.ck_m) > n:
                prof.snapshot(self, self.ck_wall[-1])

        def finish(self):
            super().finish()
            prof.snapshot(self, self.wall_seconds)

    EnvelopeSelector.solve, CCPCGSelector.solve = timed_solve(saved["env"]), timed_solve(saved["cg"])
    M.run_segment, M.RunRecord, problem.joint = run_segment, Record, timed_joint

    def detach():
        EnvelopeSelector.solve, CCPCGSelector.solve = saved["env"], saved["cg"]
        M.run_segment, M.RunRecord = saved["seg"], saved["rec"]

    return detach


def run_timed(method, K, seed, out_root, *, budget, hidden, device, threads):
    import torch
    from abm import config as C
    from abm import methods as M
    from abm import model as MD
    from abm.objective import make_problem
    from abm.steppers import STEP_RULE_BY_TAG
    r = C.BEST[K]["uniform"] if method == "uniform" else None
    name = ("grab" if r is None else f"uniform_r{r}") + ("" if hidden == MD.HIDDEN else f"_h{hidden}")
    leg = Path(out_root) / f"k{K}" / f"{name}_seed{seed}"
    if (leg / "summary.json").exists():
        print(f"[skip] {leg} exists", flush=True)
        return
    if threads:
        torch.set_num_threads(int(threads))
    paper_hidden, MD.HIDDEN = MD.HIDDEN, int(hidden)    # read when the network and theta_0 are made
    try:
        problem = make_problem(C.DIGITS[K], C.RHO[K], C.mu_of(K), batch_size=C.BATCH_SIZE, sampler_seed=seed,
                               n_probes=C.N_PROBES, probe_seed=C.PROBE_SEED, device=device)
        print(f"[{leg.name}] K = {K}, n = {problem.n}, d = {problem.d}, {problem.device_description}, "
              f"budget {budget:,.0f}", flush=True)
        cuda = problem.stoch.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        prof = Prof(cuda)
        detach = attach(prof, problem)
        rule, schedule = STEP_RULE_BY_TAG[C.STEP_RULE], C.SCHEDULE[K]
        try:                                            # the calls of abm.experiment.run_leg
            if method == "grab":
                rec = M.run_adaptive(problem, rule, budget, schedule, C.SEGMENTS,
                                     C.CCP_CG_DECISIONS if C.SELECTOR[K] == "ccp_cg" else None, selector=C.SELECTOR[K])
            else:
                rec = M.run_uniform(problem, rule, budget, schedule, r, C.SEGMENTS)
        finally:
            detach()
    finally:
        MD.HIDDEN = paper_hidden
    t = prof.t
    leg.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(leg / "grams.npz", gram_stack=np.asarray(rec.grams, dtype=float), fvals=np.asarray(rec.fvals),
                        seg_grads=np.asarray(rec.seg_grads, dtype=float), seg_lams=np.asarray(rec.seg_lams, dtype=float))
    np.savez_compressed(leg / "profile.npz", **{f"ck_{k}": np.asarray([row[k] for row in prof.rows], dtype=float)
                                                for k in prof.rows[0]})
    seconds = {"wall": rec.wall_seconds, "selection": t["sel"], "segments": t["seg"],
               "segments_full_evaluations": t["joint"], "bundle": t["add"], "recording": t["prof"],
               "other": rec.wall_seconds - t["sel"] - t["seg"] - t["add"] - t["prof"]}
    summary = {"K": K, "digits": list(C.DIGITS[K]), "method": "adaptive" if r is None else "uniform", "param": r,
               "seed": int(seed), "budget": float(budget), "hidden": int(hidden), "n": problem.n, "d": problem.d,
               "device": problem.device_description, "torch_threads": int(torch.get_num_threads()),
               "spent": float(rec.budget.spent()), "segments": len(rec.grams) - 1, "rejections": rec.rejections,
               "ck_grads": rec.ck_grads, "ck_wall": rec.ck_wall, "ck_m": rec.ck_m,
               "profile": {"seconds": seconds, "full_evaluations": prof.n_joint,
                           "bundle_bytes_per_point": (K + 1) ** 2 * 8,
                           "gpu_peak": float(torch.cuda.max_memory_allocated()) if cuda else None}}
    write_json(leg / "summary.json", summary)
    print(f"[{leg.name}] {summary['segments']:,} segments, {rec.wall_seconds:.0f}s = selection {t['sel']:.1f}s + "
          f"segments {t['seg']:.1f}s (exact evaluations {t['joint']:.1f}s) + bundle {t['add']:.1f}s + "
          f"rest {seconds['recording'] + seconds['other']:.1f}s -> {leg}", flush=True)


def certify(leg):
    from abm.certify import certify_k3
    from abm.envelope import coeffs, envelope, envelope_max
    from abm.meter import CERT_GAP, CERT_TIME_LIMIT
    leg = Path(leg)
    if (leg / "certify.json").exists():
        print(f"[skip] {leg / 'certify.json'} exists", flush=True)
        return
    Q = np.ascontiguousarray(np.load(leg / "grams.npz")["gram_stack"], dtype=float)
    ck_m = [int(m) for m in json.loads((leg / "summary.json").read_text())["ck_m"]]
    K, rows, lam = int(Q.shape[1]), [], None
    for m in ck_m:
        if K == 3:
            res = certify_k3(Q[:m], gap=CERT_GAP, lam0=lam, time_limit=CERT_TIME_LIMIT)
            lam = res["lam"]
            rows.append({"m": m, "lower_gn": float(np.sqrt(max(res["lower"], 0.0))),
                         "upper_gn": float(np.sqrt(max(res["upper"], 0.0))), "certified": bool(res["certified"]),
                         "seconds": float(res["seconds"])})
        else:
            t0 = time.perf_counter()
            a, b, c = coeffs(Q[:m])
            s, w = envelope(np.arange(a.size), a, b, c)
            value, _ = envelope_max(s, w, a, b, c)
            rows.append({"m": m, "gn": float(np.sqrt(max(value, 0.0))), "seconds": time.perf_counter() - t0})
    out = {"K": K, "threads": os.environ.get("OMP_NUM_THREADS"), "total_seconds": sum(r["seconds"] for r in rows)}
    out.update({key: [r[key] for r in rows] for key in rows[0]})
    write_json(leg / "certify.json", out)
    last = rows[-1]
    print(f"[{leg.name}] {len(rows)} checkpoints in {out['total_seconds']:.0f}s; final bundle ({last['m']:,} points): "
          f"{last.get('gn', last.get('upper_gn')):.4e} in {last['seconds']:.2f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for what in ("grab", "uniform"):
        p = sub.add_parser(what)
        p.add_argument("--K", type=int, choices=(2, 3), required=True)
        p.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
        p.add_argument("--budget", type=float, default=480_000.0, help="gradient calls")
        p.add_argument("--hidden", type=int, default=96, help="width of the dense layer (the paper: 96)")
        p.add_argument("--device", default="cpu", help="cpu or cuda")
        p.add_argument("--threads", type=int, default=4, help="torch CPU threads")
        p.add_argument("--out", default=str(ROOT / "runs_rebuttal" / "timing"))
    p = sub.add_parser("certify")
    p.add_argument("legs", nargs="+", help="run folders with grams.npz and summary.json")
    a = ap.parse_args()
    if a.what == "certify":
        for leg in a.legs:
            certify(leg)
        return
    for seed in a.seeds:
        run_timed(a.what, a.K, seed, a.out, budget=a.budget, hidden=a.hidden, device=a.device, threads=a.threads)


if __name__ == "__main__":
    main()
