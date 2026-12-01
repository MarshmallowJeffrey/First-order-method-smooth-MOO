"""GRAB runs of ../run_all.sh repeated with a per-solve CPU profile; bundles checked against the release runs.
    python profiling.py      -> results/profiling/"""
import json

import _setup  # noqa: F401  (one thread, paths)
from mogym import config, envs
from variants.adaptive import adaptive

for name in ("fishwood", "fruittree_d6"):
    task = config.TASKS[name]; model = envs.build(name)
    stem = _setup.OUT / "profiling" / name / "adaptive" / "adaptive"
    adaptive(model, config.smoothness(name), task["budget"], stem, state_tol=config.STATE_TOL, profile=True, **task["adaptive"])
    new = json.loads(stem.with_suffix(".json").read_text())["npz_sha256"]
    ref = json.loads((_setup.RELEASE / name / "adaptive" / "adaptive.json").read_text())["npz_sha256"]
    print(f"{name}: bundle identical to the release run: {new == ref}")
