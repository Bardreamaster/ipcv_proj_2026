"""Run named experiments from the command line (used to train the notebook's experiments in parallel)."""
import sys
import as2_core as c

for spec in sys.argv[1:]:
    name, *kv = spec.split(",")
    kwargs = {}
    for item in kv:
        k, v = item.split("=")
        kwargs[k] = eval(v)
    c.train(c.Config(name=name, **kwargs))
