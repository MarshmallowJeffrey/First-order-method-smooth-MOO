"""Collects the numbers of the four experiments.
    python tables.py      -> results/tables.json"""
import json
import statistics

import numpy as np

import _setup  # noqa: F401  (one thread, paths)
from mogym import points

REL, OUT = _setup.RELEASE, _setup.OUT
B = {"fishwood": 157000, "fruittree_d6": 60000}
COLS = {t: [round(f * b) for f in (0.10, 0.25, 0.50, 1.00)] for t, b in B.items()}
at = lambda pairs, c: [g for calls, g in pairs if calls <= c][-1]
jl = lambda p: [json.loads(x) for x in open(p) if x.strip()]


def pairs_json(path, skip_rounds=True):
    m = json.loads(open(path).read())
    return [(c["component_gradients"], c["gn"]) for c in m["checkpoints"] if not (skip_rounds and c.get("kind") == "round")]


def pairs_adaptive(root, task):
    _, cv = points.adaptive_curve(root, task, 2 if task == "fishwood" else 6)
    return [(v["calls"], v["gn"]) for v in cv]


grab_fw = pairs_json(REL / "fishwood" / "adaptive" / "adaptive.json")
grab_ft = [(r["calls"], r["upper"]) for r in json.loads((REL / "fruittree_d6" / "adaptive" / "adaptive_upper.json").read_text())["rows"]]
T = {}
# 1. SURF with cumulative bundles (N = 256)
c = COLS["fishwood"]
T["surf_bundles"] = {"SURF, current slots": [at(pairs_json(REL / "fishwood" / "surf" / "N256.json"), x) for x in c],
                     "SURF, best of every 5 steps": [at(pairs_json(OUT / "surf_bundles" / "block5" / "N256.json"), x) for x in c],
                     "SURF, every iterate": [at(pairs_json(OUT / "surf_bundles" / "all" / "N256.json"), x) for x in c],
                     "GRAB": [at(grab_fw, x) for x in c]}
# 2. warm-start ablation
S = OUT / "step2_ablation"
T["step2_ablation"] = {
    "fishwood": {"UD (r = 512), random initialization": [at(pairs_adaptive(S / "grid_random", "fishwood"), x) for x in c],
                 "UD (r = 512), warm start": [at(pairs_adaptive(S / "grid_step2", "fishwood"), x) for x in c],
                 "SURF (N = 256), random initialization": [at(pairs_json(S / "surf_random" / "N256.json"), x) for x in c],
                 "SURF (N = 256), warm start": [at(pairs_json(S / "surf_step2" / "N256.json"), x) for x in c],
                 "GRAB, warm start": [at(grab_fw, x) for x in c]},
    "fruittree_d6": {"UD (r = 6), random initialization": [at(pairs_adaptive(S / "grid_random", "fruittree_d6"), x) for x in COLS["fruittree_d6"]],
                     "UD (r = 6), warm start": [at(pairs_adaptive(S / "grid_step2", "fruittree_d6"), x) for x in COLS["fruittree_d6"]],
                     "GRAB, warm start (upper bound)": [at(grab_ft, x) for x in COLS["fruittree_d6"]]}}
# 3. gradient descent at given tolerances
G = OUT / "gradient_descent"; EPS = ("0.01", "0.003", "0.001")
reps = [json.loads((G / f"grab_run{i}.json").read_text())["first"] for i in range(1, 6)]
med = lambda e, k: statistics.median(r[e][k] for r in reps)
grab = {e: dict(calls=reps[0][e]["calls"], selection=med(e, "select"), improvement=med(e, "improvement_total")) for e in EPS}
for e in EPS:
    grab[e]["total"] = grab[e]["selection"] + grab[e]["improvement"]
R = json.loads((G / "graddiam.json").read_text())["r"]
grid = {}
for e in EPS:
    u = json.loads((G / f"grid_r{R[e]}.json").read_text()); f = u["first"].get(e)
    if f:
        imp = f["cpu"]["improvement"] + f["cpu"]["step2"]
        grid[e] = dict(r=R[e], certified=True, calls=f["calls"], improvement=imp, certification=f["cert_scratch_cpu"])
    else:
        imp = u["cpu"]["improvement"] + u["cpu"]["step2"]
        grid[e] = dict(r=R[e], certified=False, residual=u["end_gn"], calls=u["calls"], improvement=imp, certification=u["end_cert_scratch_cpu"])
    grid[e]["total"] = grid[e]["improvement"] + grid[e]["certification"]
sf = json.loads((G / "surf" / "N128.json").read_text())["first"]
surf = {e: dict(calls=sf[e]["calls"], selection=sf[e]["wupd_cpu"], improvement=sf[e]["train_cpu"] - sf[e]["wupd_cpu"],
                certification=sf[e]["cert_scratch_cpu"], total=sf[e]["train_cpu"] + sf[e]["cert_scratch_cpu"]) for e in EPS if e in sf}
T["gradient_descent"] = dict(grab=grab, grid=grid, surf=surf)
# 4. profiling
P = {}
for task in ("fishwood", "fruittree_d6"):
    m = json.loads((OUT / "profiling" / task / "adaptive" / "adaptive.json").read_text())
    P[task] = {k: np.asarray(m["profile"][k]) for k in ("n", "select", "step2", "inner", "update")}
p = P["fishwood"]; tot = sum(p[k].sum() for k in ("select", "step2", "inner", "update"))
shares_gd = [100 * grab[e]["selection"] / grab[e]["total"] for e in EPS]
T["time_shares"] = dict(paper_fishwood=dict(calls=B["fishwood"], train_cpu=json.loads((REL / "fishwood" / "adaptive" / "adaptive.json").read_text())["checkpoints"][-1]["train_cpu"],
                                            selection_pct=100 * p["select"].sum() / tot, improvement_pct=100 * (1 - p["select"].sum() / tot)),
                        gd_fishwood=dict(calls=[grab[e]["calls"] for e in EPS], time=[grab[e]["total"] for e in EPS],
                                         selection_pct=shares_gd, improvement_pct=[100 - s for s in shares_gd]))
cert = jl(OUT / "profiling" / "ft_certificates.jsonl"); p = P["fruittree_d6"]; ft = {}
REC = 8 * (6 * 6 + 2 * 6 + 1) / 1024  # KiB per bundle point: K^2 + 2K + 1 numbers for selection and certification
for eps in (1.5e-3, 1.2e-3, 1e-3):
    g = [x for x in cert if x["method"] == "GRAB" and x["eps"] == eps][0]; m = p["n"] <= g["bundle"]
    sel = float(p["select"][m].sum()); imp = float((p["update"] + p["inner"] + p["step2"])[m].sum())
    row = dict(GRAB=dict(certified=True, calls=g["calls"], bundle=g["bundle"], selection=sel, improvement=imp, certification=g["scratch_cpu"],
                         kib_per_point=REC, kib=g["bundle"] * REC))
    ud = [x for x in cert if x["method"] == "UD" and x["eps"] == eps and x.get("certified")]
    if ud:
        u = min(ud, key=lambda x: x["calls"])
        row["UD"] = dict(r=u["r"], certified=True, calls=u["calls"], bundle=u["bundle"], improvement=u["train_cpu"], certification=u["scratch_cpu"],
                         kib_per_point=REC, kib=u["bundle"] * REC)
    else:  # no grid run reaches eps: the run with the lowest lower estimate at the end of the budget
        u = min([x for x in cert if x["method"] == "UD" and x["eps"] == eps], key=lambda x: x["end_lower"])
        row["UD"] = dict(r=u["r"], certified=False, lower=u["end_lower"], calls=u["end_calls"], bundle=u["end_bundle"],
                         improvement=u["end_train_cpu"], kib_per_point=REC, kib=u["end_bundle"] * REC)
    ft[str(eps)] = row
T["fruit_tree"] = ft
(OUT / "tables.json").write_text(json.dumps(T, indent=1))
print(json.dumps(T, indent=1))
