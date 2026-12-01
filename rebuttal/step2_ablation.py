"""Uniform grid (r = 512 on FishWood, 6 on Fruit Tree) and SURF (N = 256, FishWood) with and without the warm start (Step 2).
    python step2_ablation.py      -> results/step2_ablation/"""
import _setup  # noqa: F401  (one thread, paths)
from mogym import config, envs
from variants.adaptive import adaptive
from variants.surf_adam import surf

for name, r in (("fishwood", 512), ("fruittree_d6", 6)):
    task = config.TASKS[name]; model = envs.build(name)
    for start in ("step2", "random"):
        adaptive(model, config.smoothness(name), task["budget"], _setup.OUT / "step2_ablation" / f"grid_{start}" / name / "adaptive" / "adaptive",
                 state_tol=config.STATE_TOL, select="grid", start=start, grid_r=r, sigma=1.0, **task["adaptive"])
task = config.TASKS["fishwood"]; model = envs.build("fishwood")
for label, kw in (("surf_step2", dict(step2=True)), ("surf_random", dict(sigma=1.0))):
    surf(model, 256, _setup.OUT / "step2_ablation" / label / "N256", rounds=config.MAX_ROUNDS, inner_steps=5,
         inner_lr=task["adaptive"]["lr"], every=task["every"], budget=task["budget"], rule=config.SURF_RULE,
         state_tol=config.STATE_TOL, bundle="block5", call_cap=task["budget"], **kw)
