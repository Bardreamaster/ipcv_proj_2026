"""Train every experiment of as2_core in parallel worker processes (one GPU, CPU-bound loading)."""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import as2_core as c

which = sys.argv[1] if len(sys.argv) > 1 else "dev"
parallel = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def pending(mode):
    """Runs of `mode`; the staged modes return only the next stage, which depends on the previous one."""
    if mode == "dev":
        return c.all_configs()
    if mode == "p2b":  # greedy search, one stage at a time, then the input-shape comparison
        _, _, todo = c.p2b_search(train_missing=False)
        return todo or c.p2b_inputs(train_missing=False)[2]
    if mode == "final":
        return c.final_configs()
    if mode == "all":
        return pending("p2b") or pending("final")
    raise ValueError(mode)


exclude = tuple(x for x in os.environ.get("EXCLUDE", "").split(",") if x)


def todo_list():
    return [cfg for cfg in pending(which) if not (c.RESULTS_DIR / f"{cfg.name}.json").exists()
            and not cfg.name.startswith(exclude or ("\0",))]


def run(cfg):
    # another process (e.g. an earlier, interrupted queue) may already be training this run
    while subprocess.run(["pgrep", "-f", f"name='{cfg.name}'"], capture_output=True).returncode == 0:
        time.sleep(30)
    if (c.RESULTS_DIR / f"{cfg.name}.json").exists():
        return
    code = f"import as2_core as c; c.train(c.{cfg!r})"
    with open(f"logs/{cfg.name}.log", "w") as log:
        subprocess.run([sys.executable, "-c", code], stdout=log, stderr=subprocess.STDOUT)
    print(time.strftime("%H:%M"), "done", cfg.name, flush=True)


# the staged modes are re-evaluated after each batch: the next stage depends on the results
while todo := todo_list():
    print(time.strftime("%H:%M"), f"{len(todo)} runs to do:", [cfg.name for cfg in todo], flush=True)
    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(run, todo))
    if not all((c.RESULTS_DIR / f"{cfg.name}.json").exists() for cfg in todo):
        sys.exit("some runs failed, see logs/")
print(time.strftime("%H:%M"), "nothing left to do", flush=True)
