"""Event-dependent CPU SNN simulation as a scheduling microbenchmark.

Each task simulates a separate sparse recurrent LIF microcircuit.
Tasks have genuinely variable event volumes; they are NOT partitions
of a single coupled network.  Only synaptic event propagation is sparse.
"""
import os
from time import perf_counter


def simulate(config):
    import numpy as np
    start = perf_counter()
    rng = np.random.default_rng(int(config["seed"]))
    n = int(config["neurons"])
    steps = int(config["steps"])
    out_degree = int(config["out_degree"])
    rate = float(config["input_rate"])
    if not (0.0 <= rate <= 1.0):
        raise ValueError("input_rate must be between 0 and 1")
    # Same static sparse network throughout the simulation.
    targets = rng.integers(0, n, size=(n, out_degree))
    weights = rng.uniform(0.04, 0.14, size=(n, out_degree))
    membrane = np.zeros(n, dtype=np.float64)
    incoming = np.zeros(n, dtype=np.float64)
    total_spikes = 0
    total_synaptic_events = 0
    for _ in range(steps):
        external = rng.random(n) < rate
        membrane = 0.92 * membrane + incoming + 1.05 * external
        firing = np.flatnonzero(membrane >= 1.0)
        membrane[firing] = 0.0
        total_spikes += len(firing)
        total_synaptic_events += len(firing) * out_degree
        incoming.fill(0.0)
        if len(firing):
            np.add.at(incoming, targets[firing].ravel(), weights[firing].ravel())
    return {"trial": int(config["trial"]), "neurons": n, "steps": steps,
            "out_degree": out_degree, "input_rate": rate,
            "spikes": total_spikes, "synaptic_events": total_synaptic_events,
            "elapsed_s": round(perf_counter() - start, 5), "pid": os.getpid()}


def make_circuits(n=24, seed=12):
    import random
    r = random.Random(seed)
    return [{"trial": i, "seed": 100 + i,
             "neurons": r.choice([400, 800, 1600, 3200]),
             "steps": r.choice([100, 200, 400]),
             "out_degree": r.choice([4, 8, 16]),
             "input_rate": r.choice([0.01, 0.05, 0.15, 0.30])}
            for i in range(n)]


if __name__ == "__main__":
    from pprint import pprint
    pprint(simulate(make_circuits(1)[0]))
