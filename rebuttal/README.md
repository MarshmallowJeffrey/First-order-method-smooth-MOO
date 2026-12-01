# Rebuttal experiments (MO-Gymnasium)

Additional runs on FishWood and Fruit Tree Navigation. They use the package `mogym` and the results of `../run_all.sh`:

```sh
./run_all.sh            # repository root: writes results/
./rebuttal/run_all.sh   # writes rebuttal/results/
```

| Experiment | Script | Code |
|---|---|---|
| SURF with cumulative bundles | `surf_bundles.py` | `variants/surf_adam.py` |
| Warm-start (Step 2) ablation | `step2_ablation.py` | `variants/adaptive.py`, `variants/surf_adam.py` |
| Gradient descent at given tolerances | `gradient_descent.py`, `smoothness.py`, `graddiam.py` | `variants/gd.py`, `variants/surf_gd.py` |
| Profiling and Fruit Tree certificates | `profiling.py`, `ft_certificates.py` | `variants/adaptive.py` |

`tables.py` collects the numbers. Runs are serial with one numerical thread; times are single-thread CPU times.
