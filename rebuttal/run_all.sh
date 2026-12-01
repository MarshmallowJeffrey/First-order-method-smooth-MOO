#!/bin/sh
# Runs of the rebuttal, after ../run_all.sh (which writes ../results).  Serial, one numerical thread.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
$PY surf_bundles.py
$PY step2_ablation.py
$PY smoothness.py
$PY graddiam.py
$PY gradient_descent.py
$PY profiling.py
$PY ft_certificates.py
$PY tables.py
