# SNN + Task Scheduling Research Starter

Two research tracks:

1. **Parallel/distributed optimization of SNNs**: independent PyTorch SNN training trials, with controlled workloads and serial/static/dynamic/LPT scheduling.
2. **Event-driven scheduling benchmark**: separate sparse recurrent LIF circuits with variable synaptic-event counts, to compare scheduling policies.

The code is a small, reproducible **research scaffold**, not a claimed state-of-the-art SNN implementation. The surrogate-gradient SNN uses only PyTorch, so installation of an additional spiking library is unnecessary for the first run.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

In an HPC environment, install the compatible CPU/CUDA build of PyTorch per https://pytorch.org/get-started/locally/ . Do not rely on system defaults to select the GPU build.

## Experiment 1: one SNN trial

```bash
python snn_trial.py
```

The model uses Bernoulli/Poisson-like temporal input spikes, a single LIF hidden layer trained with a surrogate gradient, and a non-spiking two-class readout. The signal is intentionally synthetic to avoid dataset download or preprocessing overhead.

## Experiment 2: local CPU HPO scheduling

```bash
SNN_DEVICE=cpu TORCH_NUM_THREADS=1 python hpo_local.py --schedule sequential --trials 12 --output hpo_serial.json
SNN_DEVICE=cpu TORCH_NUM_THREADS=1 python hpo_local.py --schedule static --workers 4 --trials 12 --output hpo_static.json
SNN_DEVICE=cpu TORCH_NUM_THREADS=1 python hpo_local.py --schedule dynamic --workers 4 --trials 12 --output hpo_dynamic.json
SNN_DEVICE=cpu TORCH_NUM_THREADS=1 python hpo_local.py --schedule lpt --workers 4 --trials 12 --output hpo_lpt.json
```

* `static`: fixed round-robin assignment to one task *chunk* per worker, intentionally preventing load redistribution.
* `dynamic`: one task submitted at a time, with the process pool assigning tasks when workers become free.
* `lpt`: dynamic dispatch with an inexpensive estimated-cost ordering.

All produce JSON/CSV summaries. There are no test-set evaluations; the accuracy is **validation accuracy**, not final generalization performance. Hyperparameter tuning should not inspect a held-out test set.

**Important benchmarking note:** `ProcessPoolExecutor` spawn startup and PyTorch initialization are included in the local wall times. Run several repetitions and control for warm caches, CPU/GPU oversubscription, and contention before interpreting speedups.

## Experiment 3: TORCPY distributed HPO

Install `torcpy` and `mpi4py` using your supported MPI installation, e.g. from https://github.com/CEID-HPCLAB/torc_py . Run **one TORCPY worker thread per MPI rank**; for GPU use, bind each rank to a distinct GPU and export `SNN_DEVICE=cuda`.

```bash
# CPU example (two MPI processes)
TORCPY_WORKERS=1 SNN_DEVICE=cpu mpirun -np 2 python hpo_torcpy.py --trials 12 --policy static --output torc_static.json
TORCPY_WORKERS=1 SNN_DEVICE=cpu mpirun -np 2 python hpo_torcpy.py --trials 12 --policy steal --output torc_steal.json
```

On an allocated Slurm node with four GPUs, a possible setup (subject to site-specific MPI/Slurm compatibility):

```bash
# Submit from an allocation with GPU-per-task binding configured:
TORCPY_WORKERS=1 SNN_DEVICE=cuda TORCH_NUM_THREADS=1 srun --mpi=pmix \
  --ntasks=4 --cpus-per-task=4 --gpus-per-task=1 \
  --gpu-bind=single:1 python hpo_torcpy.py --trials 24 --policy steal
```

**Check that `CUDA_VISIBLE_DEVICES` exposes exactly the assigned GPU to each rank.** Device `cuda:0` is then relative to that visibility mask. Torch initialises CUDA inside each trial function, not in the main controller. Avoid multiple competing torch workers on one GPU until intentional GPU concurrency and memory policies are implemented.

This TORCPY integration follows the repository's documented `start`, `submit`, `wait`, `num_nodes`, `num_local_workers`, `node_id`, and stealing API. It was *not* run against your live TorcPy/MPI installation here.

## Experiment 4: variable event-driven workloads

```bash
python event_sim.py
python schedule_events.py --tasks 36 --workers 4 --schedule serial --output event_serial.json
python schedule_events.py --tasks 36 --workers 4 --schedule static --output event_static.json
python schedule_events.py --tasks 36 --workers 4 --schedule dynamic --output event_dynamic.json
python schedule_events.py --tasks 36 --workers 4 --schedule lpt --output event_lpt.json
```

Each task is a standalone recurrent LIF circuit. Spike propagation is sparse and runtime varies with workload size, event rate, and out-degree. This demonstrates coarse-grained **batch scheduling**, not yet distributed simulation of a single coupled SNN. Going beyond this to partition neuron populations requires explicitly handling cross-partition synaptic events and temporal causality.

## How to extend toward a paper

1. Substitute a genuinely temporal dataset: SHD, SSC, DVS Gesture. Keep train/validation/test separated and document event framing.
2. Compare snnTorch, Norse, or GeNN; measure dense versus sparse event handling.
3. Add scheduling baselines: block static, round-robin, random stealing, LPT, model-based prediction, and online adaptive scheduling. Make the difference between *policy* and *input order* explicit.
4. Increase the number of trials, vary training durations and neuron count, include multiple seeds; record latency, throughput, useful work, imbalance, MPI communication, GPU utilisation, and memory.
5. For HPO, compare at fixed trial count **and** fixed wall-time budget; include quality-versus-time plots and fixed accuracy target time-to-solution.
6. Compare independent trials on many GPUs versus DDP training of one model. They address different parallelism levels.
7. For partitioned SNN execution, create a DAG of (population block, time chunk) tasks, with explicit synchronization across dependencies, and explore sparse event aggregation across ranks.

## Correctness / reproducibility cautions

* `spike_fraction` is a **proxy for neural activity**, not a measurement of energy consumption.
* The toy `event_sim` performs a dense membrane update at each time step even though synaptic scatter is sparse; use an event-queue simulator for strict event-driven execution.
* GPU kernel operations are asynchronous. The trial synchronizes its GPU before returning elapsed time; measure energy separately with system instrumentation.
* Results from different `steps` settings have different effective input windows; use carefully standardized work definitions in performance comparisons.
* Real application measurements will differ from CPU toy examples and from PyTorch dense tensor kernels, which do not automatically exploit spike sparsity.

## Experiment 5: TORCPY batch scheduling of sparse simulations

```bash
TORCPY_WORKERS=1 mpirun -np 4 python event_torcpy.py --tasks 48 --policy static --output circuits_static.json
TORCPY_WORKERS=1 mpirun -np 4 python event_torcpy.py --tasks 48 --policy steal --output circuits_steal.json
```

For a more compute-heavy SNN training benchmark (as opposed to a quick demo), raise the number of examples and epochs:

```bash
SNN_DEVICE=cpu python hpo_local.py --trials 24 --epochs 12 --ntrain 2048 --nval 512 --workers 4 --schedule dynamic
```

### Relevant prior work and where novelty must differ

Thomas Firmin, Pierre Boulet, and El-Ghazali Talbi published **"Parallel hyperparameter optimization of spiking neural networks"** in *Neurocomputing* 609 (2024), article 128483. The paper already demonstrates asynchronous HPO on multi-GPU HPC systems with constrained Bayesian optimization and **silent-network early stopping**. Code: https://github.com/ThomasFirmin/hpo_snn . Therefore *parallel SNN HPO itself is not a new contribution*.

Good differentiation: a reusable task runtime, distributed work stealing plus measured SNN-aware execution-time models, resource-sensitive dispatch across heterogeneous CPUs/GPUs, joint application of early stopping and scheduling, nested HPO/simulation task graphs, communication-aware population-level partitioning, and controlled throughput/latency comparisons against established baselines.
