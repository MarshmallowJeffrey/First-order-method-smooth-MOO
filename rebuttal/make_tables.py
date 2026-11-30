#!/usr/bin/env python
"""The MNIST tables of the author response, from the runs of the scripts in this folder (numpy only).

    python rebuttal/make_tables.py                  # reads runs_rebuttal/; writes rebuttal/results/tables.md, numbers.json
    python rebuttal/make_tables.py --runs <folder>

Residual: the worst-case gradient norm GN*(B) = max over lambda in the simplex of min over the bundle B of
||grad F_lambda||.  K = 2: computed exactly with the lower envelope (abm/envelope.py).  K = 3: the certified interval
of abm/certify.py (relative gap 1e-3 of the squared value); GRAB is shown by its upper end.  Over the sampling seeds
41, 42, 43, residuals are combined by their geometric mean and times, gradient calls and bundle sizes by their mean.
Times depend on the machine: the runs used one GPU each (an RTX A5000 for the timed runs and the other digits, an
RTX 2080 Ti for the others) and one CPU thread for the certificates of the timed runs; the certification time of the
gradient descent baselines is measured here, on the machine that runs this script.  A table whose runs are missing
is skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

import numpy as np  # noqa: E402

from abm.envelope import EnvelopeSelector  # noqa: E402  (numpy only)
from other_digits import PAPER, draw_digits  # noqa: E402  (numpy only)

SEEDS = (41, 42, 43)
BUDGETS = (48_000, 120_000, 240_000, 480_000)
BEST = {2: (("adaptive", None), ("uniform", 60), ("surf", 38)), 3: (("adaptive", None), ("uniform", 24))}
START_RULE = {2: (("uniform_random", "UD with random initialization", " (r = 60)"),
                  ("uniform_warm", "UD with warm start", " (r = 60)"),
                  ("surf_random", "SURF with random initialization", " (N = 38)"),
                  ("surf_warm", "SURF with warm start", " (N = 38)"),
                  ("grab", "GRAB with warm start", "")),
              3: (("uniform_random", "UD with random initialization", " (r = 24)"),
                  ("uniform_warm", "UD with warm start", " (r = 24)"),
                  ("grab", "GRAB with warm start", ""))}


def load(p):
    return json.loads(Path(p).read_text())


def gn(v):
    return math.sqrt(max(float(v), 0.0))


def geo(v):
    return None if any(x is None for x in v) else float(np.exp(np.mean(np.log(v))))


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(x, digits=3):
    """A residual as in the response: 1.85 × 10⁻¹."""
    if x is None:
        return "–"
    m, k = f"{x:.{digits - 1}e}".split("e")
    return f"{m} × 10{str(int(k)).translate(SUP)}"


def tol(e):
    """A tolerance as in the response: 10⁻¹, 5 × 10⁻²."""
    k = math.floor(math.log10(e) + 1e-9)
    m = round(e / 10 ** k)
    return ("" if m == 1 else f"{m} × ") + "10" + str(k).translate(SUP)


def sec(x):
    """A time as in the response: three decimals below 1, three significant digits below 100, whole numbers above."""
    return "–" if x is None else f"{x:.3f}" if x < 1 else f"{x:.3g}" if x < 100 else f"{x:,.0f}"


def pct(v):
    """Percentages, one value if they agree to 0.1%, else the range."""
    lo, hi = f"{100 * min(v):.1f}%", f"{100 * max(v):.1f}%"
    return lo if lo == hi else f"{lo}–{hi}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def leg_name(method, param, seed):                     # abm.experiment.leg_name
    return {"adaptive": "adaptive", "uniform": f"uniform_r{param}", "surf": f"surf_N{param}"}[method] + f"_seed{seed}"


# ---------------------------------------------------------------------------------------------------------------
def other_digits(runs):
    """The paper's runs on other digits: the residual at the end of the budget."""
    def final(run):                                    # the paper's convention (its main table)
        if run["method"] == "adaptive" and "audit_gn_upper" in run:     # K = 3 GRAB: the smallest certified upper end
            return float(np.min(run["audit_gn_upper"]))
        return float(run["audit_gn"][-1])               # else the audit at the end (K = 3: the certified lower end)

    drawn, out, rows = draw_digits(), {}, []
    for K in (2, 3):
        paper = {leg_name(r["method"], r["param"], r["seed"]): r for r in load(ROOT / "results" / f"k{K}.json")["runs"].values()}
        screen = sorted(load(ROOT / "results" / f"screening_k{K}.json"), key=lambda r: (-r["C_bal"], -r["C_mean"]))
        ranks = [tuple(sorted(r["digits"])) for r in screen]
        for digits in (PAPER[K], drawn[K]):
            folder = runs / "other_digits" / f"k{K}_d{''.join(map(str, digits))}"
            get = (paper.__getitem__ if digits == PAPER[K] else lambda name: load(folder / name / "summary.json"))
            vals = {m: geo([final(get(leg_name(m, p, s))) for s in SEEDS]) for m, p in BEST[K]}
            name = "{" + ", ".join(map(str, digits)) + "}"
            out[name] = dict(vals, K=K, paper_digits=digits == PAPER[K], conflict_rank=ranks.index(digits) + 1,
                             of=len(ranks))
            rows.append([f"{name} ({'paper' if digits == PAPER[K] else 'new'}; {ranks.index(digits) + 1} of {len(ranks)})",
                         sci(vals["adaptive"], 2)] +
                        [f"{sci(vals[m], 2)} ({vals[m] / vals['adaptive']:.1f}×), {'r' if m == 'uniform' else 'N'} = "
                         f"{dict(BEST[K])[m]}" if m in vals else "not run" for m in ("uniform", "surf")])
    return out, ["Residual at the end of the budget (480,000 gradient calls); in brackets the ratio to GRAB.  The paper's "
                 "rows are its runs (results/k2.json, k3.json); the new digit sets are drawn at random "
                 "(rebuttal/other_digits.py).", ""] + table(["Digits (conflict rank)", "GRAB", "Uniform grid", "SURF"], rows)


def start_rule(runs):
    """Ablation of the starting rule: the residual of the bundle after B gradient calls."""
    out, md = {}, []
    for K in (2, 3):
        out[f"K={K}"], rows = {}, []
        for variant, label, cfg in START_RULE[K]:
            per = []
            for s in SEEDS:
                leg = runs / "start_rule" / f"k{K}" / f"{variant}_seed{s}"
                if K == 3:                             # the certified upper end at the budgets (start_rule.py)
                    per.append([r["upper_gn"] for r in load(leg / "certify_budgets.json")["rows"]])
                    continue
                z = np.load(leg / "grams.npz")         # all points with at most B gradient calls, exact envelope
                Q, c, sel, vals = np.asarray(z["gram_stack"], float), np.asarray(z["seg_grads"], float), EnvelopeSelector(), []
                for B in BUDGETS:
                    vals.append(None if c[-1] < B - 200 else gn(sel.solve(Q[:int(np.searchsorted(c, B, side="right"))])[0]))
                per.append(vals)
            g = [geo([p[i] for p in per]) for i in range(len(BUDGETS))]
            out[f"K={K}"][variant] = dict(zip(map(str, BUDGETS), g))
            rows.append([label] + [sci(v) + cfg for v in g])
        md += table([f"MNIST, K={K}"] + [f"{B:,} calls" for B in BUDGETS], rows)
    return out, ["Residual of the bundle after B gradient calls.  Random initialization: every solve starts from a new "
                 "draw of the network's initialization; warm start: from the last accepted point of the run "
                 "(rebuttal/start_rule.py).", ""] + md


def scale(runs):
    """GRAB with wider networks: the cost of a stored point."""
    out, md = {}, []
    for K in (2, 3):
        legs = sorted((runs / "scale" / f"k{K}").glob("grab*_seed*/summary.json"), key=lambda f: load(f)["d"])
        if not legs:
            raise FileNotFoundError(runs / "scale" / f"k{K}")
        rows = []
        for f in legs:
            sm = load(f)
            p, s = sm["profile"], sm["profile"]["seconds"]
            r = {"d": sm["d"], "hidden": (sm["d"] - 64 * 26 - K) // (65 + K), "n": sm["n"],      # d = 64*26 + 65 H + (H + 1) K
                 "exact_evaluation_ms": 1e3 * s["segments_full_evaluations"] / p["full_evaluations"],
                 "share_of_training_time": s["segments_full_evaluations"] / s["wall"],
                 "adding_the_point_ms": 1e3 * s["bundle"] / sm["segments"],
                 "bundle_bytes_per_point": p["bundle_bytes_per_point"],
                 "gpu_peak_gib": p["gpu_peak"] / 2 ** 30 if p.get("gpu_peak") else None}
            out.setdefault(f"K={K}", []).append(r)
            ms, two = r["exact_evaluation_ms"], (lambda v: "–" if v is None else f"{v:.2f}" if v < 1 else f"{v:.1f}")
            rows.append([f"{r['d']:,} ({r['hidden']:,})", f"{ms:.1f}" if ms < 100 else f"{ms:,.0f}",
                         f"{100 * r['share_of_training_time']:.0f}%", two(r["adding_the_point_ms"]),
                         str(r["bundle_bytes_per_point"]), two(r["gpu_peak_gib"])])
        md += table([f"MNIST, K = {K}: parameters d (hidden width)", "Exact evaluation per stored point (ms)",
                     "Share of training time spent on exact evaluation", "Adding the point to the bundle (ms)",
                     "Bundle storage per point (bytes)", "Peak GPU memory (GiB)"], rows)
    return out, ["GRAB's runs of the paper with a wider dense layer, 10,000 gradient calls each (rebuttal/timing.py "
                 "--hidden).", ""] + md


def gd(runs):
    """Gradient descent to a tolerance (two digits)."""
    folder = runs / "gd"

    def grab(eps):
        s = load(folder / f"grab_eps{eps:g}" / "summary.json")
        t = s["seconds"]
        return {"certified": s["certified"], "calls": s["gradient_calls"], "total": t["wall"], "selection": t["selection"],
                "improvement": t["starting_points"] + t["gradient_descent"] + t["other"], "certification": None}

    def baseline(name, eps):
        """The first point at which the residual is at most eps (none: the end of the run); one exact check of that
        bundle from scratch, timed here; SURF's slot placement up to there."""
        s, c, z = load(folder / name / "summary.json"), np.load(folder / name / "curve.npz"), np.load(folder / name / "grams.npz")
        hit = np.flatnonzero(np.asarray(c["curve_gn"]) <= eps)
        if hit.size:
            k = int(hit[0])
            m, calls, wall = int(c["curve_m"][k]), float(c["curve_calls"][k]), float(c["curve_wall"][k])
        else:
            m, calls, wall = int(s["bundle_points"]), float(s["gradient_calls"]), float(s["wall_seconds"])
        Q, cert, sel = np.asarray(z["gram_stack"], dtype=float)[:m], float("inf"), None
        for _ in range(3):                             # the fastest of three, against other load on the machine
            t0 = time.perf_counter()
            EnvelopeSelector().solve(Q)
            cert = min(cert, time.perf_counter() - t0)
        if "decision_seconds" in s:                    # SURF: every round costs the same; the round reached
            sel = float(s["decision_seconds"])
            if hit.size:
                visit = int(np.searchsorted(np.asarray(z["visit_calls"]), calls, side="right")) - 1
                sel *= (2 * (visit // int(s["slots"])) + 1) / (2 * int(s["rounds"]) + 1)
        return {"certified": bool(hit.size), "calls": calls, "total": wall + cert, "selection": sel,
                "improvement": wall - (sel or 0.0), "certification": cert}

    E = (0.1, 0.01)
    out = {"GRAB": {str(e): grab(e) for e in E}, "Grid (r = 60)": {str(e): baseline("uniform_r60", e) for e in E},
           "SURF (N = 38)": {str(e): baseline("surf_N38", e) for e in E}}
    rows = []
    for name, r in out.items():
        a, b = r["0.1"], r["0.01"]

        def two(key, f=sec):
            return f"{f(a[key])} / {f(b[key])}"
        rows.append([name.split(" ")[0], " / ".join(tol(e) for e in E),
                     f"{'yes' if a['certified'] else 'no'} / {'yes' if b['certified'] else 'no'}",
                     f"{a['calls']:,.0f} / {b['calls']:,.0f}", two("total") + " s",
                     "none" if a["selection"] is None else two("selection") + " s", two("improvement") + " s",
                     "in selection" if name == "GRAB" else two("certification") + " s"])
    return out, ["Two digits, full-gradient descent (rebuttal/gd.py).  GRAB stops when its certificate holds (the "
                 "certificate is the value of its selection); the grid and SURF run to 480,000 gradient calls and are "
                 "read at their first point with residual at most eps, plus one exact check of that bundle from "
                 "scratch (certification time, measured on this machine).", ""] + \
        table(["Method", "Target ε", "Certified", "Gradient calls", "Total time", "Preference selection time",
               "Improvement time", "Certification time"], rows)


def time_split(runs):
    """Where the time goes: the paper's GRAB runs (timed) and GRAB with gradient descent to a tolerance."""
    sm = [load(runs / "timing" / "k2" / f"grab_seed{s}" / "summary.json") for s in SEEDS]
    cert = np.mean([load(runs / "timing" / "k2" / f"grab_seed{s}" / "certify.json")["seconds"][-1] for s in SEEDS])
    wall = np.mean([x["profile"]["seconds"]["wall"] for x in sm])
    sel = np.mean([x["profile"]["seconds"]["selection"] for x in sm])
    total = wall + cert
    out = {"paper_K2": {"budget": float(sm[0]["budget"]), "calls": float(np.mean([x["spent"] for x in sm])),
                        "wall": float(wall), "certification": float(cert),
                        "time": float(total), "selection_share": float(sel / total),
                        "improvement_share": float((wall - sel) / total), "certification_share": float(cert / total)}}
    g = [load(runs / "gd" / f"grab_eps{e:g}" / "summary.json") for e in (0.05, 0.02, 0.01)]
    out["grab_gd"] = {str(x["eps"]): {"certified": x["certified"], "calls": x["gradient_calls"], "time": x["seconds"]["wall"],
                                      "selection_share": x["seconds"]["selection"] / x["seconds"]["wall"]} for x in g}
    p, q = out["paper_K2"], list(out["grab_gd"].values())
    cert_col = [("yes" if x["certified"] else "no") for x in q]
    rows = [["Paper, K = 2", "none", "no test", f"{p['budget']:,.0f}", f"{sec(p['time'])} s",
             f"{100 * p['selection_share']:.1f}% / {100 * p['improvement_share']:.1f}% / {100 * p['certification_share']:.1f}%"],
            ["GRAB with GD, K = 2", " / ".join(out["grab_gd"]), cert_col[0] if len(set(cert_col)) == 1 else " / ".join(cert_col),
             " / ".join(f"{x['calls']:,.0f}" for x in q), " / ".join(sec(x["time"]) for x in q) + " s",
             f"{pct([x['selection_share'] for x in q])} / {pct([1 - x['selection_share'] for x in q])} / in selection"]]
    return out, ["The paper's GRAB runs repeated with timers (rebuttal/timing.py, K = 2, RTX A5000; time includes one "
                 "certificate of the final bundle, one CPU thread) and GRAB with gradient descent to a tolerance "
                 "(rebuttal/gd.py).", ""] + \
        table(["Run", "ϵ", "Certified", "Gradient calls", "Time", "Selection / improvement / certification"], rows)


def k3_timing(runs):
    """K = 3: time and memory at the first checkpoint whose certificate is at most eps (none: the end of the run)."""
    out, rows = {}, []
    for name, label in (("grab", "GRAB"), ("uniform_r24", "UD")):
        out[label] = {}
        for eps in (0.1, 0.05, 0.02):
            per = []
            for s in SEEDS:
                leg = runs / "timing" / "k3" / f"{name}_seed{s}"
                P, c = np.load(leg / "profile.npz"), load(leg / "certify.json")
                hit = np.flatnonzero(np.asarray(c["upper_gn"]) <= eps)
                j = int(hit[0]) if hit.size else len(c["m"]) - 1
                i = int(np.flatnonzero(P["ck_m"] == c["m"][j])[0])
                per.append({"certified": bool(hit.size), "m": float(P["ck_m"][i]), "calls": float(P["ck_grads"][i]),
                            "selection": float(P["ck_t_sel"][i]), "improvement": float(P["ck_t_seg"][i] + P["ck_t_add"][i]),
                            "certification": float(c["seconds"][j]), "bundle_bytes": float(P["ck_bundle_bytes"][i])})
            use = [p for p in per if p["certified"]] or per
            r = {k: float(np.mean([p[k] for p in use])) for k in use[0] if k != "certified"}
            n_cert = sum(p["certified"] for p in per)
            r.update(certified="yes" if n_cert else "no", certified_seeds=n_cert,
                     total=float(np.mean([p["selection"] + p["improvement"] + p["certification"] for p in use])),
                     kib_per_point=r["bundle_bytes"] / r["m"] / 1024)
            out[label][str(eps)] = r
        q = list(out[label].values())

        def col(key, f=sec, unit=""):
            return " / ".join(f(x[key]) for x in q) + unit
        rows.append([label, " / ".join(tol(float(e)) for e in out[label]), col("certified", str),
                     col("calls", lambda v: f"{v:,.0f}"), col("m", lambda v: f"{v:,.0f}"),
                     "none" if name != "grab" else col("selection", unit=" s"), col("improvement", unit=" s"),
                     col("certification", unit=" s"), col("total", unit=" s"), f"{q[0]['kib_per_point']:.3f}",
                     col("bundle_bytes", lambda v: f"{v / 1024:,.0f} KiB" if v < 2 ** 20 else f"{v / 2 ** 20:.2g} MiB")])
    return out, ["Three digits: the paper's GRAB and best uniform grid (r = 24) repeated with timers (rebuttal/timing.py, "
                 "RTX A5000), read at the first checkpoint whose certified residual is at most ε (not certified: the "
                 "end of the run); certification: the certificate of that bundle (one CPU thread).  Means over the "
                 "certified seeds (none certified: all seeds).", ""] + \
        table(["Method", "Target ϵ", "Certified?", "Gradient calls", "Bundle size", "Preference selection time",
               "Improvement time", "Certification time", "Total time", "KiB / point", "Total MiB"], rows)


TABLES = (("other_digits", "The paper's runs on other digits", other_digits),
          ("start_rule", "Ablation of the starting rule", start_rule),
          ("scale", "Scaling the model size", scale),
          ("gd", "Gradient descent to a tolerance", gd),
          ("time_split", "Selection, improvement and certification time", time_split),
          ("k3_timing", "Three objectives: time and memory against the bundle size", k3_timing))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs_rebuttal"), help="the folder of the runs")
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    numbers, md = {}, ["# MNIST tables of the author response", "",
                       f"Made by rebuttal/make_tables.py from {runs.name}/ on {time.strftime('%Y-%m-%d')}.", ""]
    for key, title, build in TABLES:
        t0 = time.time()
        try:
            numbers[key], lines = build(runs)
        except FileNotFoundError as err:
            numbers[key], lines = None, [f"Not made: {err.filename or err} is missing.", ""]
        md += [f"## {title}", ""] + lines
        print(f"[{key}] {'done' if numbers[key] is not None else 'skipped'} ({time.time() - t0:.0f}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1))
    (out / "tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
