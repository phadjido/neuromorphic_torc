"""TORCPY scheduling of independent variable-cost recurrent LIF simulations."""
import argparse
import json
import time
import torcpy as torc
from event_sim import make_circuits, simulate


def task(config):
    r = simulate(config)
    r["mpi_rank"] = torc.node_id()
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=36)
    parser.add_argument("--policy", choices=["static", "steal"], default="steal")
    parser.add_argument("--output", default="event_torcpy.json")
    args = parser.parse_args()
    if args.tasks < 1:
        parser.error("tasks must be >= 1")
    if torc.num_local_workers() != 1:
        raise RuntimeError("For rank-based qid assignment set TORCPY_WORKERS=1")
    num_ranks = torc.num_nodes()
    if args.policy == "steal":
        torc.enable_stealing()
    start = time.perf_counter()
    futures = [torc.submit(task, cfg, qid=i % num_ranks)
               for i, cfg in enumerate(make_circuits(args.tasks))]
    torc.wait()
    results = [f.result() for f in futures]
    elapsed = time.perf_counter() - start
    if args.policy == "steal":
        torc.disable_stealing()
    results.sort(key=lambda r: r["trial"])
    with open(args.output, "w") as fp:
        json.dump({"policy": args.policy, "ranks": num_ranks,
                   "wall_s": elapsed, "results": results}, fp, indent=2)
    print(f"{args.policy}: {args.tasks} tasks across {num_ranks} ranks in {elapsed:.3f}s", flush=True)


if __name__ == "__main__":
    torc.start(main)
