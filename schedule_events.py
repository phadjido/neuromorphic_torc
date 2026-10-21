"""Compare static allocation and dynamic task dispatch for event simulation."""
import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter
from event_sim import make_circuits, simulate


def run_chunk(configs):
    return [simulate(c) for c in configs]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tasks", type=int, default=24)
    p.add_argument("--schedule", choices=["serial", "static", "dynamic", "lpt"], default="dynamic")
    p.add_argument("--output", default="event_results.json")
    args = p.parse_args()
    if args.workers < 1 or args.tasks < 1:
        p.error("workers and tasks must be positive")
    configs = make_circuits(args.tasks)
    t0 = perf_counter()
    results = []
    if args.schedule == "serial":
        results = [simulate(c) for c in configs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            if args.schedule == "static":
                chunks = [configs[i::args.workers] for i in range(args.workers)]
                futures = [pool.submit(run_chunk, c) for c in chunks if c]
            else:
                if args.schedule == "lpt":
                    # Coarse estimate: synaptic events + dense neuron updates.
                    configs.sort(key=lambda c: c["neurons"] * c["steps"] *
                                 (1 + c["out_degree"] * c["input_rate"]), reverse=True)
                futures = [pool.submit(simulate, c) for c in configs]
            for fut in as_completed(futures):
                result = fut.result()
                results.extend(result if isinstance(result, list) else [result])
    wall = round(perf_counter() - t0, 4)
    results.sort(key=lambda x: x["trial"])
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"schedule": args.schedule, "workers": args.workers,
                   "wall_s": wall, "results": results}, f, indent=2)
    print(f"{args.schedule}: {len(results)} tasks on {args.workers} workers; wall={wall}s")
    print(f"Processed {sum(x['synaptic_events'] for x in results):,} synaptic events")


if __name__ == "__main__":
    main()
