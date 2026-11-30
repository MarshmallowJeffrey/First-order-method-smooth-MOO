# MNIST experiments of the author response

The scripts in this folder rerun the MNIST experiments reported in the author response and make its tables.  They use
the package `abm/` of this repository unchanged: the scripts call the paper's code (`abm.experiment.run_leg`,
`abm.methods`) and change one thing from outside (the start rule, timers, the width of the network), and `gd.py`
replaces the SVRG / Adam segments by gradient descent.  Requirements are those of the repository
(`requirements.txt`); the runs need a GPU with float64 support.

| table of the response | script | runs | GPU hours |
|---|---|---|---|
| The paper's runs on other digits | `other_digits.py` | 15 | 17 |
| Ablation of the starting rule (MNIST, K = 2 and K = 3) | `start_rule.py` | 24 | 29 |
| Exact evaluation for larger models (K = 2 and K = 3) | `timing.py grab --hidden` | 7 | 2 |
| Gradient descent to a target tolerance (two digits) | `gd.py` | 6 | 1.5 |
| Selection, improvement and certification time (K = 2) | `timing.py grab`, `gd.py` | 3 (+ the gd runs) | 3 |
| Runtime and memory against the bundle size (K = 3) | `timing.py grab`, `timing.py uniform` | 6 | 7 |

All tables, from the runs:

    python rebuttal/make_tables.py        # numpy only; writes rebuttal/results/tables.md and numbers.json

`rebuttal/results/` holds the tables as made from our runs.  Each script writes its runs to `runs_rebuttal/<script>/`
(`--out` changes this) and skips a run whose results are there.  Hours are for one RTX A5000 or RTX 2080 Ti per run;
runs are independent and can go in parallel (`--seeds 41` etc.).

## The experiments

**Other digits.**  The paper's digits {4, 9} and {4, 7, 9} are the most conflicting pair and triple of the conflict
screening.  `draw_digits()` draws one other pair and one other triple at random (`numpy.random.RandomState(3454)`, the
pair first, uniform among the sets other than the paper's): {2, 9} and {0, 4, 8}.  The runs are the paper's runs of
GRAB and of the best configuration of each baseline (uniform grid r = 60 and SURF N = 38 for two digits, r = 24 for
three), with the digits replaced; r, N and the step rule are not tuned again.

    python rebuttal/other_digits.py --K 2 --device cuda
    python rebuttal/other_digits.py --K 3 --device cuda

**Starting rule.**  The paper's runs of the best uniform grid (UD), of SURF and of GRAB with the start of every solve
replaced (a solve: the five segments at one weight).  *Random initialization*: a new draw of the network's
initialization (Gaussian weights, `abm.model.initial_point` with a seed of its own), evaluated on the full data
(K gradient calls, charged), with the Adam state cleared.  *Warm start*: GRAB's rule, the last accepted point of the
run, with one Adam state cleared when the weight changes; the weights stay those of the grid (in its order) or of
SURF's slots.  K = 3 runs certify the residual at the four budgets after the run (`certify_budgets.json`).

    python rebuttal/start_rule.py --K 2 --device cuda
    python rebuttal/start_rule.py --K 3 --device cuda

**Timing.**  The paper's GRAB runs (and the uniform grid r = 24 for K = 3) with timers attached to the λ-search, the
segments, the exact evaluation at the end of every segment and the bundle update; the bundle is the paper's point for
point.  `certify` then computes the residual of the saved bundle at every checkpoint on one CPU thread (K = 3: the
certified interval of `abm/certify.py`, as the paper's audit; K = 2: the exact envelope built from scratch).  With
`--hidden` the dense layer is widened (d = 64·26 + 65 H + (H + 1) K) and the run is 10,000 gradient calls.

    python rebuttal/timing.py grab --K 2 --device cuda
    python rebuttal/timing.py grab --K 3 --device cuda
    python rebuttal/timing.py uniform --K 3 --device cuda
    python rebuttal/timing.py certify runs_rebuttal/timing/k2/* runs_rebuttal/timing/k3/*      # CPU, about 3.5 hours
    for H in 96 960 4800 19200; do
        python rebuttal/timing.py grab --K 2 --hidden $H --budget 10000 --seeds 41 --device cuda --out runs_rebuttal/scale
    done
    for H in 96 960 4800; do
        python rebuttal/timing.py grab --K 3 --hidden $H --budget 10000 --seeds 41 --device cuda --out runs_rebuttal/scale
    done

**Gradient descent.**  The two-digit problem with full-gradient descent in place of the SVRG / Adam segments, step
1/L by backtracking (no valid smoothness constant is known for the network).  GRAB is Algorithm 1 with a tolerance ε
(Step 2 chooses the starting point from the bundle; Step 3 runs to ‖∇F_λ‖ ≤ ε/3); its certificate is the value of its
selection, so it stops by itself.  The grid (r = 60) and SURF (N = 38) run 15 descent steps per visit, every visit
starting with Step 2, for the paper's 480,000 gradient calls; they are read at their first point with residual at most
ε.  Step 2 needs the stored bundle points: about 43 GB for a baseline run (`--store-dir`, deleted at the end).

    python rebuttal/gd.py grab --device cuda                       # eps = 0.1, 0.05, 0.02, 0.01
    python rebuttal/gd.py uniform --device cuda --store-dir /scratch/gd
    python rebuttal/gd.py surf --device cuda --store-dir /scratch/gd

## Notes

* Residuals are deterministic given the GPU; on another GPU model or library version they agree with ours up to the
  run-to-run variation (see the reproducibility notes of the repository).  Times depend on the hardware.
* The certification time of the gradient descent baselines is one exact check of the bundle from scratch, measured by
  `make_tables.py` on the machine that runs it as the fastest of three checks (the response quotes 0.119 / 14.9 s for
  the grid and 0.108 / 15.8 s for SURF, measured on a laptop CPU).  SURF's slot placement up to its first point at
  ε = 0.1 is estimated from its total, since every round costs the same.
