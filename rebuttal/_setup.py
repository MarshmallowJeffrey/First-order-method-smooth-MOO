"""One numerical thread (reported times are single-thread CPU times); the repository and this folder on sys.path."""
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
RELEASE = ROOT / "results"   # written by ../run_all.sh
OUT = HERE / "results"       # written by the scripts of this folder
