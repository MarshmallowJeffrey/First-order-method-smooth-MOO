"""GRAB (five runs), the uniform grid (Algorithm 6, r of Proposition 8) and SURF (N = 128) on FishWood with GD at the
tolerances 1e-2, 3e-3, 1e-3.
    python gradient_descent.py      (after graddiam.py) -> results/gradient_descent/"""
import json

import _setup  # noqa: F401  (one thread, paths)
from mogym import config
from variants import gd
from variants.surf_gd import surf

EPS = (1e-2, 3e-3, 1e-3)
out = _setup.OUT / "gradient_descent"; out.mkdir(parents=True, exist_ok=True)
for rep in range(1, 6):
    (out / f"grab_run{rep}.json").write_text(json.dumps(gd.run_grab(EPS), indent=1))
R = json.loads((out / "graddiam.json").read_text())["r"]
for e in EPS:
    r = R[str(e)]
    (out / f"grid_r{r}.json").write_text(json.dumps(gd.run_ud(r, EPS), indent=1))
task = config.TASKS["fishwood"]
surf(gd.model, 128, out / "surf" / "N128", L=gd.L, eps=EPS, rounds=config.MAX_ROUNDS, inner_steps=gd.M, every=task["every"],
     budget=task["budget"], rule=config.SURF_RULE, call_cap=500_000)
