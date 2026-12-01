"""Fruit Tree: first checkpoint certified at 1.5e-3 / 1.2e-3 / 1e-3 (branch and bound) and the time of one certificate from
scratch, for GRAB and the uniform grid (r = 1, ..., 6).
    python ft_certificates.py      -> results/profiling/ft_certificates.jsonl"""
import heapq
import json
import time

import numpy as np

import _setup  # noqa: F401  (one thread, paths)
from mogym import bounds, points
from mogym import lambda_solvers as ls

ls.CG_MIN_ROWS = 100
B = 60000; SEC = 60; SCRATCH = 1800; MAXL = 3_000_000; EPS = (1.5e-3, 1.2e-3, 1e-3)
REL = _setup.RELEASE / "fruittree_d6"


def bnb(Q, sizes, eps, seconds):
    """Branch and bound carried along bundle prefixes `sizes`, target eps; returns per-step rows until the first certificate."""
    scale = (eps / (1 + bounds.GUARD)) ** 2; bounds._Q = Q / scale; K = Q.shape[1]
    verts = np.empty((MAXL, K, K)); bnd = np.empty(MAXL); nsz = np.zeros(MAXL, dtype=np.int64)
    free = list(range(MAXL - 1, -1, -1)); heap = []; rows = []

    def add(V, b, n):
        if b <= 1.0:
            return
        i = free.pop(); verts[i] = V; bnd[i] = b; nsz[i] = n; heapq.heappush(heap, (-b, i))

    for k, n in enumerate(sizes):
        c0 = time.process_time(); lps = 0; stopped = "certified"
        if k == 0:
            add(np.eye(K), bounds._bound(np.eye(K), n), n); lps += 1
        while heap:
            if time.process_time() >= c0 + seconds:
                stopped = "time"; break
            batch, tasks, held, nsplit = [], [], [], len(free)
            while heap and len(batch) + len(held) < 32:
                i = heapq.heappop(heap)[1]
                if nsz[i] < n:
                    batch.append(i); tasks.append(("rebound", verts[i].copy()))
                elif nsplit > 0:
                    batch.append(i); tasks.append(("split", verts[i].copy())); nsplit -= 1
                else:
                    held.append(i)
            for i in held:
                heapq.heappush(heap, (-bnd[i], i))
            if not batch:
                stopped = "leaves"; break
            for (kind, _), out, i in zip(tasks, bounds._work((tasks, n)), batch):
                parent = bnd[i]; free.append(i)
                if kind == "rebound":
                    add(verts[i].copy(), min(parent, out[0]), n); lps += 1
                else:
                    add(out[0], min(parent, out[1]), n); add(out[2], min(parent, out[3]), n); lps += 2
        rows.append(dict(bundle=int(n), cpu=time.process_time() - c0, lps=lps, stopped=stopped, leaves=len(heap)))
        if stopped == "certified":
            break
    return rows


def runs():
    meta, curve = points.adaptive_curve(_setup.RELEASE, "fruittree_d6", 6)
    J = np.load(REL / "adaptive" / "adaptive.npz")["J"]
    cps = [(c["component_gradients"], c["bundle_size"], v["gn"], c["train_cpu"]) for c, v in zip(meta["checkpoints"], curve)
           if c["component_gradients"] <= B]
    yield "GRAB", None, J @ J.transpose(0, 2, 1), cps
    for r in range(1, 7):
        m = json.loads((REL / "uniform" / f"r{r}.json").read_text()); Q = np.load(REL / "uniform" / f"r{r}.npz")["Q"]
        cps = [(c["component_gradients"], c["bundle_size"], c["gn"], c["train_cpu"]) for c in m["checkpoints"]
               if c.get("kind") == "calls" and c["component_gradients"] <= B]
        yield "UD", r, Q, cps


path = _setup.OUT / "profiling" / "ft_certificates.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
with open(path, "w") as fh:
    for method, r, Q, cps in runs():
        for eps in EPS:
            cand = [c for c in cps if c[2] <= eps]
            out = dict(method=method, r=r, eps=eps, end_calls=cps[-1][0], end_bundle=cps[-1][1], end_lower=cps[-1][2], end_train_cpu=cps[-1][3])
            if cand:
                seq = cps[cps.index(cand[0]):]
                rows = bnb(Q, [c[1] for c in seq], eps, SEC)
                ok = rows[-1]["stopped"] == "certified"; at = seq[len(rows) - 1]
                out.update(reached=True, certified=ok, calls=at[0], bundle=at[1], lower=at[2], train_cpu=at[3],
                           carried_cpu=float(sum(x["cpu"] for x in rows)), carried_checkpoints=len(rows))
                if ok:
                    s = bnb(Q, [at[1]], eps, SCRATCH)[0]
                    out.update(scratch_cpu=s["cpu"], scratch_certified=s["stopped"] == "certified")
            else:
                out.update(reached=False)
            fh.write(json.dumps(out) + "\n"); fh.flush(); print(json.dumps(out), flush=True)
