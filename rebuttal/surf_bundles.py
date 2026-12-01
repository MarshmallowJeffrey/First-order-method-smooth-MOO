"""SURF on FishWood, N = 256 (K_S = 25, lr 0.03), keeping the best of every 5 steps or every iterate.
    python surf_bundles.py      -> results/surf_bundles/"""
import _setup  # noqa: F401  (one thread, paths)
from mogym import config, envs
from variants.surf_adam import surf

task = config.TASKS["fishwood"]; spec = task["surf"]; model = envs.build("fishwood")
for bundle in ("block5", "all"):
    surf(model, 256, _setup.OUT / "surf_bundles" / bundle / "N256", rounds=config.MAX_ROUNDS, inner_steps=spec["K_S"],
         inner_lr=spec["lr"], every=task["every"], budget=task["budget"], rule=config.SURF_RULE, state_tol=config.STATE_TOL,
         bundle=bundle)
