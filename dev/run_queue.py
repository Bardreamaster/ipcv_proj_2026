"""Train every experiment of as2_core in parallel worker processes (one GPU, CPU-bound loading)."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import as2_core as c

which = sys.argv[1] if len(sys.argv) > 1 else "dev"
parallel = int(sys.argv[2]) if len(sys.argv) > 2 else 3
cfgs = c.all_configs() if which == "dev" else []
if which == "sweep":
    cfgs = c.all_configs()[:len(c.P1_LR_SWEEP)]
if which == "p2b":
    cfgs = [cfg for cfg in c.all_configs() if cfg.name.startswith("dev_p2_b")]
if which == "batch1":  # runs that do not depend on the Part 1 learning rate
    cfgs = [cfg for cfg in c.all_configs() if cfg.name.startswith("dev_p2_b") or cfg.name == "dev_p1_lr0.008_s0"]
if which == "final_p1p2a":
    cfgs = [c.final_config(t, r, s) for t, r in (("p1", c.P1_RECIPE), ("p2a", c.P2A_RECIPE)) for s in c.SEEDS]
if which == "final_b3":  # started early: B3 is clearly ahead on val; the notebook re-checks the choice
    cfgs = [c.final_config("p2b", c.P2B_STEPS["B3: B1 + 448 px input"], s) for s in c.SEEDS]
if which == "final":
    cfgs = c.final_configs()
exclude = tuple(x for x in os.environ.get("EXCLUDE", "").split(",") if x)
todo = [cfg for cfg in cfgs if not (c.RESULTS_DIR / f"{cfg.name}.json").exists() and not cfg.name.startswith(exclude or ("\0",))]
print(f"{len(todo)} runs to do", flush=True)


def run(cfg):
    code = f"import as2_core as c; c.train(c.{cfg!r})"
    with open(f"logs/{cfg.name}.log", "w") as log:
        subprocess.run([sys.executable, "-c", code], stdout=log, stderr=subprocess.STDOUT)
    print(time.strftime("%H:%M"), "done", cfg.name, flush=True)


with ThreadPoolExecutor(parallel) as pool:
    list(pool.map(run, todo))
