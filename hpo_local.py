"""Reproducible CPU task-scheduling comparison using standard library.

Examples:
  python hpo_local.py --workers 4 --schedule dynamic
  python hpo_local.py --workers 4 --schedule static
  python hpo_local.py --workers 4 --schedule lpt
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
from snn_trial import make_trials, run_trial, predicted_cost


def run_chunk(chunk):
    return [run_trial(cfg) for cfg in chunk]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--ntrain", type=int, default=256)
    p.add_argument("--nval", type=int, default=128)
    p.add_argument("--schedule", choices=["sequential", "static", "dynamic", "lpt"], default="dynamic")
    p.add_argument("--output", default="hpo_results.json")
    args = p.parse_args()
    if args.workers < 1 or args.trials < 1:
        p.error("workers and trials must be >= 1")
    os.environ.setdefault("TORCH_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("SNN_DEVICE", "cpu")
    if os.environ["SNN_DEVICE"] != "cpu":
        p.error("hpo_local.py compares CPU scheduling only; use SNN_DEVICE=cpu")
    configs = make_trials(args.trials, epochs=args.epochs,
                          ntrain=args.ntrain, nval=args.nval)
    start = perf_counter()
    results = []
    if args.schedule == "sequential":
        results = [run_trial(cfg) for cfg in configs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as executor:
            if args.schedule == "static":
                chunks = [configs[i::args.workers] for i in range(args.workers)]
                futures = [executor.submit(run_chunk, chunk) for chunk in chunks if chunk]
            else:
                if args.schedule == "lpt":
                    configs.sort(key=predicted_cost, reverse=True)
                futures = [executor.submit(run_trial, cfg) for cfg in configs]
            for fut in as_completed(futures):
                item = fut.result()  # Fail fast if a task failed.
                results.extend(item if isinstance(item, list) else [item])
    wall_s = perf_counter() - start
    results.sort(key=lambda r: r["trial"])
    best = max(results, key=lambda r: (r["accuracy"], -r["val_loss"]))
    doc = {"schedule": args.schedule, "workers": args.workers,
           "wall_s": round(wall_s, 4), "best_trial": best["trial"],
           "best_accuracy": best["accuracy"], "results": results}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    csv_name = os.path.splitext(args.output)[0] + ".csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"{args.schedule}: {len(results)} trials, {args.workers} workers, "+
          f"wall={wall_s:.2f}s; best accuracy={best['accuracy']:.3f}; "+
          f"outputs: {args.output}, {csv_name}")


if __name__ == "__main__":
    main()
