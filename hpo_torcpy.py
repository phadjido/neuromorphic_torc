"""TORCPY experiment-level SNN optimization; requires torcpy + mpi4py.

Use one TORCPY_WORKER per MPI rank when each trial trains on a GPU.
Each rank should see its assigned GPU as cuda:0 (e.g. via Slurm GPU binding).
"""
import argparse
import json
import os
import time
import torcpy as torc
from snn_trial import run_trial, make_trials


def trial_task(cfg):
    out = run_trial(cfg)
    out["mpi_rank"] = torc.node_id()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=12)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--ntrain", type=int, default=256)
    p.add_argument("--nval", type=int, default=128)
    p.add_argument("--policy", choices=["static", "steal"], default="steal")
    p.add_argument("--output", default="torcpy_results.json")
    args = p.parse_args()
    if args.trials < 1:
        p.error("trials must be >= 1")
    nranks = torc.num_nodes()
    if torc.num_local_workers() != 1:
        raise RuntimeError("This demo expects TORCPY_WORKERS=1 (one per rank)")
    configs = make_trials(args.trials, epochs=args.epochs,
                          ntrain=args.ntrain, nval=args.nval)
    start = time.perf_counter()
    if args.policy == "steal":
        torc.enable_stealing()
    tasks = []
    for i, cfg in enumerate(configs):
        # With one worker per MPI process, qid is its global worker index.
        tasks.append(torc.submit(trial_task, cfg, qid=i % nranks))
    torc.wait()
    results = [t.result() for t in tasks]
    if args.policy == "steal":
        torc.disable_stealing()
    wall = time.perf_counter() - start
    results.sort(key=lambda r: r["trial"])
    best = max(results, key=lambda r: (r["accuracy"], -r["val_loss"]))
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"policy": args.policy, "ranks": nranks, "wall_s": wall,
                   "best_trial": best["trial"], "results": results}, f, indent=2)
    print(f"policy={args.policy} ranks={nranks} wall={wall:.2f}s "+
          f"best={best['trial']} acc={best['accuracy']:.3f}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TORCH_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("SNN_DEVICE", "cpu")
    torc.start(main)
