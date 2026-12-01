"""GradDiam of FishWood (Proposition 8) and the grid resolution r = ceil(3 K GradDiam / (2 eps)) for each tolerance.
    python graddiam.py      -> results/gradient_descent/graddiam.json"""
import json
import math

import numpy as np

import _setup  # noqa: F401  (one thread, paths)
from mogym import envs
from mogym.oracle import Oracle

EPS = (1e-2, 3e-3, 1e-3)
model = envs.build("fishwood"); orc = Oracle(model); K = model["K"]
g = np.arange(-30, 30.0001, 0.1); best = 0.
for a in g:
    for b in g:
        j = orc(np.array([a, 0., b, 0.]))[1]; best = max(best, float(np.linalg.norm(j[0] - j[1])))
out = dict(graddiam=best, r={str(e): math.ceil(3 * K * best / (2 * e)) for e in EPS})
path = _setup.OUT / "gradient_descent" / "graddiam.json"; path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(out, indent=1)); print(out)
