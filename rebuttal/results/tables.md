# MNIST tables of the author response

Made by rebuttal/make_tables.py from runs_rebuttal/ on 2026-11-30.

## The paper's runs on other digits

Residual at the end of the budget (480,000 gradient calls); in brackets the ratio to GRAB.  The paper's rows are its runs (results/k2.json, k3.json); the new digit sets are drawn at random (rebuttal/other_digits.py).

| Digits (conflict rank) | GRAB | Uniform grid | SURF |
|---|---|---|---|
| {4, 9} (paper; 1 of 45) | 9.8 × 10⁻⁴ | 6.9 × 10⁻³ (7.0×), r = 60 | 6.3 × 10⁻³ (6.4×), N = 38 |
| {2, 9} (new; 26 of 45) | 4.0 × 10⁻⁴ | 4.2 × 10⁻³ (10.5×), r = 60 | 2.4 × 10⁻³ (6.0×), N = 38 |
| {4, 7, 9} (paper; 1 of 120) | 1.6 × 10⁻² | 9.0 × 10⁻² (5.6×), r = 24 | not run |
| {0, 4, 8} (new; 101 of 120) | 5.0 × 10⁻³ | 2.7 × 10⁻² (5.4×), r = 24 | not run |

## Ablation of the starting rule

Residual of the bundle after B gradient calls.  Random initialization: every solve starts from a new draw of the network's initialization; warm start: from the last accepted point of the run (rebuttal/start_rule.py).

| MNIST, K=2 | 48,000 calls | 120,000 calls | 240,000 calls | 480,000 calls |
|---|---|---|---|---|
| UD with random initialization | 1.85 × 10⁻¹ (r = 60) | 1.79 × 10⁻¹ (r = 60) | 1.68 × 10⁻¹ (r = 60) | 1.63 × 10⁻¹ (r = 60) |
| UD with warm start | 5.72 × 10⁻³ (r = 60) | 4.67 × 10⁻³ (r = 60) | 4.13 × 10⁻³ (r = 60) | 3.69 × 10⁻³ (r = 60) |
| SURF with random initialization | 2.06 × 10⁻¹ (N = 38) | 1.99 × 10⁻¹ (N = 38) | 1.87 × 10⁻¹ (N = 38) | 1.84 × 10⁻¹ (N = 38) |
| SURF with warm start | 8.59 × 10⁻³ (N = 38) | 6.98 × 10⁻³ (N = 38) | 5.72 × 10⁻³ (N = 38) | 4.90 × 10⁻³ (N = 38) |
| GRAB with warm start | 2.53 × 10⁻³ | 1.62 × 10⁻³ | 1.24 × 10⁻³ | 9.76 × 10⁻⁴ |

| MNIST, K=3 | 48,000 calls | 120,000 calls | 240,000 calls | 480,000 calls |
|---|---|---|---|---|
| UD with random initialization | 3.81 × 10⁻¹ (r = 24) | 3.42 × 10⁻¹ (r = 24) | 3.21 × 10⁻¹ (r = 24) | 3.03 × 10⁻¹ (r = 24) |
| UD with warm start | 8.68 × 10⁻² (r = 24) | 6.34 × 10⁻² (r = 24) | 5.45 × 10⁻² (r = 24) | 4.84 × 10⁻² (r = 24) |
| GRAB with warm start | 4.54 × 10⁻² | 2.97 × 10⁻² | 2.17 × 10⁻² | 1.62 × 10⁻² |

## Scaling the model size

GRAB's runs of the paper with a wider dense layer, 10,000 gradient calls each (rebuttal/timing.py --hidden).

| MNIST, K = 2: parameters d (hidden width) | Exact evaluation per stored point (ms) | Share of training time spent on exact evaluation | Adding the point to the bundle (ms) | Bundle storage per point (bytes) | Peak GPU memory (GiB) |
|---|---|---|---|---|---|
| 8,098 (96) | 8.3 | 16% | 0.10 | 72 | 0.34 |
| 65,986 (960) | 41.2 | 30% | 0.24 | 72 | 0.64 |
| 323,266 (4,800) | 182 | 32% | 1.2 | 72 | 2.0 |
| 1,288,066 (19,200) | 769 | 33% | 4.2 | 72 | 7.0 |

| MNIST, K = 3: parameters d (hidden width) | Exact evaluation per stored point (ms) | Share of training time spent on exact evaluation | Adding the point to the bundle (ms) | Bundle storage per point (bytes) | Peak GPU memory (GiB) |
|---|---|---|---|---|---|
| 8,195 (96) | 15.1 | 17% | 0.17 | 128 | 0.50 |
| 66,947 (960) | 81.8 | 35% | 0.58 | 128 | 0.95 |
| 328,067 (4,800) | 374 | 39% | 2.8 | 128 | 3.0 |

## Gradient descent to a tolerance

Two digits, full-gradient descent (rebuttal/gd.py).  GRAB stops when its certificate holds (the certificate is the value of its selection); the grid and SURF run to 480,000 gradient calls and are read at their first point with residual at most eps, plus one exact check of that bundle from scratch (certification time, measured on this machine).

| Method | Target ε | Certified | Gradient calls | Total time | Preference selection time | Improvement time | Certification time |
|---|---|---|---|---|---|---|---|
| GRAB | 10⁻¹ / 10⁻² | yes / yes | 2,962 / 49,668 | 14.5 / 253 s | 0.182 / 3.01 s | 14.3 / 250 s | in selection |
| Grid | 10⁻¹ / 10⁻² | yes / no | 3,750 / 480,000 | 17.2 / 2,654 s | none | 17.1 / 2,643 s | 0.083 / 10.4 s |
| SURF | 10⁻¹ / 10⁻² | yes / no | 3,136 / 480,000 | 14.5 / 2,389 s | 0.002 / 0.353 s | 14.4 / 2,378 s | 0.069 / 10.4 s |

## Selection, improvement and certification time

The paper's GRAB runs repeated with timers (rebuttal/timing.py, K = 2, RTX A5000; time includes one certificate of the final bundle, one CPU thread) and GRAB with gradient descent to a tolerance (rebuttal/gd.py).

| Run | ϵ | Certified | Gradient calls | Time | Selection / improvement / certification |
|---|---|---|---|---|---|
| Paper, K = 2 | none | no test | 480,000 | 3,323 s | 0.5% / 99.3% / 0.2% |
| GRAB with GD, K = 2 | 0.05 / 0.02 / 0.01 | yes | 8,926 / 24,956 / 49,668 | 45.5 / 128 / 253 s | 1.2% / 98.8% / in selection |

## Three objectives: time and memory against the bundle size

Three digits: the paper's GRAB and best uniform grid (r = 24) repeated with timers (rebuttal/timing.py, RTX A5000), read at the first checkpoint whose certified residual is at most ε (not certified: the end of the run); certification: the certificate of that bundle (one CPU thread).  Means over the certified seeds (none certified: all seeds).

| Method | Target ϵ | Certified? | Gradient calls | Bundle size | Preference selection time | Improvement time | Certification time | Total time | KiB / point | Total MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| GRAB | 10⁻¹ / 5 × 10⁻² / 2 × 10⁻² | yes / yes / yes | 9,720 / 39,550 / 298,624 | 1,045 / 4,249 / 32,076 | 2.65 / 12.7 / 232 s | 75.3 / 306 / 2,314 s | 0.585 / 2.08 / 13.4 s | 78.5 / 321 / 2,559 s | 0.125 | 131 KiB / 531 KiB / 3.9 MiB |
| UD | 10⁻¹ / 5 × 10⁻² / 2 × 10⁻² | yes / no / no | 47,258 / 479,995 / 479,995 | 5,077 / 51,557 / 51,557 | none | 360 / 3,683 / 3,683 s | 0.739 / 4.16 / 4.16 s | 361 / 3,688 / 3,688 s | 0.125 | 635 KiB / 6.3 MiB / 6.3 MiB |
