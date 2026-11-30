#!/usr/bin/env python
"""The paper's MNIST runs on a digit pair and a digit triple drawn at random.

    python rebuttal/other_digits.py --K 2 --device cuda        # {2, 9}: GRAB, uniform grid r = 60, SURF N = 38
    python rebuttal/other_digits.py --K 3 --device cuda        # {0, 4, 8}: GRAB, uniform grid r = 24

The paper's digits, {4, 9} and {4, 7, 9}, are the most conflicting pair and triple of the conflict screening
(results/screening_k2.json, results/screening_k3.json).  draw_digits() draws one other pair and one other triple:
one numpy RandomState(3454) stream, the pair first, then the triple, each uniform among the digit sets other than the
paper's.  It gives {2, 9} and {0, 4, 8}.  Everything else is the paper's run (abm.experiment.run_leg with
config.DIGITS replaced): the network, rho, mu, theta_0, the budget of 480,000 gradient calls, the step rule, the
lambda search, the sampling seeds 41, 42, 43 and the audit.  Only the best configuration of each baseline of the
paper is run (config.BEST), and r, N and the step rule are not tuned again for the new digits.
A run writes <out>/k<K>_d<digits>/<run>/summary.json and grams.npz (the format of scripts/run.py).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

PAPER = {2: (4, 9), 3: (4, 7, 9)}


def draw_digits(seed=3454):
    rng = np.random.RandomState(seed)
    drawn = {}
    for K in (2, 3):
        sets = [c for c in itertools.combinations(range(10), K) if c != PAPER[K]]
        drawn[K] = sets[int(rng.randint(len(sets)))]
    return drawn


def main():
    from abm import config as C                         # imported here: draw_digits needs numpy only
    from abm.experiment import leg_name, run_leg
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--K", type=int, choices=(2, 3), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    ap.add_argument("--budget", type=float, default=C.BUDGET, help="gradient calls")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    ap.add_argument("--out", default=str(ROOT / "runs_rebuttal" / "other_digits"))
    a = ap.parse_args()
    K, digits = a.K, draw_digits()[a.K]
    legs = [("adaptive", None)] + [(m, C.BEST[K][m]) for m in ("uniform", "surf") if m in C.BEST[K]]
    paper_digits = C.DIGITS
    C.DIGITS = {**C.DIGITS, K: digits}                  # read by run_leg when it builds the problem
    try:
        for seed in a.seeds:
            for method, param in legs:
                leg = Path(a.out) / f"k{K}_d{''.join(map(str, digits))}" / leg_name(method, param, seed)
                if (leg / "summary.json").exists():
                    print(f"[skip] {leg} exists", flush=True)
                    continue
                run_leg(K, method, param, seed, leg, budget=a.budget, device=a.device, threads=a.threads)
    finally:
        C.DIGITS = paper_digits


if __name__ == "__main__":
    main()
