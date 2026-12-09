# gpu-benchmark

Benchmarking GPU- and CPU-based linear programming solvers on [PyPSA](https://pypsa.org) power system models.

The aim is to compare wall-clock solve time and solution quality for the same network across:

- **[cuPDLPx](https://github.com/MIT-Lu-Lab/cuPDLPx)** — a GPU-accelerated first-order (PDLP) solver.
- **[cuOpt](https://github.com/NVIDIA/cuopt)** — NVIDIA's GPU solver, run with its PDLP method.
- **[Gurobi](https://www.gurobi.com)** — barrier method, crossover disabled.
- **[HiGHS](https://highs.dev)** — the `hipo` interior point solver, crossover disabled.

Because first-order methods are sensitive to problem conditioning, the benchmark can optionally
"condition" a network by giving otherwise cost-free dispatch and storage decisions a small marginal
cost, which removes degeneracy in the objective.

This repository has been built around benchmarking models derived from the [gb-dispatch-model PyPSA workflow](https://github.com/open-energy-transition/gb-dispatch-model).

## Repository layout

| Path | Contents |
| --- | --- |
| [test_solve.py](test_solve.py) | CLI entry point: load a network, optionally segment it, solve, and record the timing. |
| [extras/](extras/) | Custom PyPSA constraint functions (`dispatch`, `redispatch`) and the ETYS boundary data they use. This is specific to [gb-dispatch-model PyPSA workflow](https://github.com/open-energy-transition/gb-dispatch-model) models |
| [analysis/compare_results.ipynb](analysis/compare_results.ipynb) | Notebook comparing solved networks and timings. |
| [models/](models/) | Input networks (`*.nc`, not tracked in git). |
| [results/](results/) | Solved networks, optional MPS dumps, and `timings.yaml` (not tracked in git). |
| [logs/](logs/) | Solver logs and Slurm job output (not tracked in git). |
| [submit-cpu.sh](submit-cpu.sh) / [submit-gpu.sh](submit-gpu.sh) | Slurm array job scripts for the CPU and GPU benchmark sweeps. |

## Setup

Dependencies are managed with [pixi](https://pixi.sh):

```bash
pixi install -e cpu       # Gurobi + HiGHS (linux-64, osx-arm64)
pixi install -e cupdlpx   # cuPDLPx from conda-forge (linux-64 only)
pixi install -e cuopt     # cuOpt (linux-64 only)
pixi install -e analyse   # Jupyter + plotly for the analysis notebook
```

Gurobi requires a valid licence; cuPDLPx and cuOpt require an NVIDIA GPU and are only available for `linux-64`.

## Running a benchmark

```bash
pixi run -e cpu python test_solve.py gurobi models/<my-model>.nc \
    --custom_constraints dispatch \
    --segment 2920 \
    --condition_dispatch --condition_storage
```

Arguments:

- `SOLVER_NAME` — one of `cuopt`, `cupdlpx`, `gurobi`, `highs`.
- `MODEL_PATH` — path to a PyPSA network file.

Options:

| Option | Effect |
| --- | --- |
| `--custom_constraints {dispatch,redispatch}` | Apply the matching `extra_functionality` from [extras/](extras/). |
| `--segment N` | Temporally segment the network to `N` segments before solving. |
| `--condition_dispatch` | Give zero-cost generators, links, storage units, and stores a small marginal cost. |
| `--condition_storage` | Give storage a small state-of-charge and spill cost. |
| `--scale` | Clip tiny and huge values in the network data and apply PyPSA's [numerical scaling](https://docs.pypsa.org/latest/user-guide/optimization/numerical-scaling/) (`BUS_SCALING`, `GLOBAL_CONSTRAINT_SCALING`, `OBJECTIVE_SCALING` in [test_solve.py](test_solve.py)). HiGHS runs drop `user_bound_scale` when scaling. |
| `--dump_mps` | Also write the model out in MPS format. |
| `--log_dir` / `--output_dir` | Override the default `logs/` and `results/` directories. |

Each run appends `{filename: seconds}` to `results/timings.yaml` and writes the solved network to
`results/`, with the applied conditioning and segmentation encoded in the filename.

All solvers are given a 1800 s time limit (`TIMELIMIT` in [test_solve.py](test_solve.py)).

## Running on a cluster

[submit-cpu.sh](submit-cpu.sh) and [submit-gpu.sh](submit-gpu.sh) are Slurm array jobs that sweep the
conditioning options for each solver.
Both expect the repository to live at `/scratch/htc/$USER/gpu-benchmark`; adjust the `cd` target and the `--partition` if yours differs.
[submit-gpu.sh](submit-gpu.sh) runs each GPU solver in its own pixi environment on one A100 GPU, 40 GB or 80 GB (`--partition=gpu --gres=gpu:1 --constraint=A100`, see the [ZIB partition docs](https://docs.pages.zib.de/z3/documentation/resources/#partitions)).

```bash
sbatch submit-cpu.sh gurobi                  # one task at a time: only one Gurobi licence can be in use at once
sbatch --array=0-11 submit-cpu.sh highs      # HiGHS needs no licence, so its tasks run in parallel
sbatch submit-gpu.sh
```

All job names start with `gpu_benchmark` (`gpu_benchmark-cpu`, `gpu_benchmark-gpu`), so filtering `sacct` output on that prefix lists the compute used by this project, e.g. `sacct -X -S 2026-11-01 --format=JobName%30,ElapsedRaw,AllocTRES%60 | grep gpu_benchmark`.
Give ad-hoc jobs the same prefix, e.g. `sbatch -J gpu_benchmark-adhoc ...`.

### OET benchmark models

[submit-benchmark.sh](submit-benchmark.sh) runs every network in `/scratch/htc/oet/pypsa-benchmark-networks` with Gurobi (CPU) and cuOpt (one A40 GPU), with no crossover. Gurobi uses barrier and cuOpt uses PDLP (`--method`). cuOpt's barrier is left out, because it failed with a factorization error on every model tested.
Each model runs with and without noisy costs (`--noisy_costs`).
`--noisy_costs` adds a small random value to every cost listed in [noisy_costs.yaml](noisy_costs.yaml): the marginal costs of generators, links, storage units and stores, the cost of stored energy in storage units and stores (`marginal_cost_storage`, sized at about 1% of the smallest marginal cost in the model), the cost of spilling energy from storage units and stores (`spill_cost`), the start-up, shut-down and stand-by costs of generators and links (these apply only to committable assets), and the capital costs of generators, lines, links, storage units and stores.
Each asset gets one value per cost, added to its static cost and to its time-varying cost where it has one.
The value takes the sign of the cost, so a negative cost becomes more negative and no cost moves towards zero.
The noise comes on top of any noise PyPSA-Eur put in the network, and on top of the costs set by `--condition_dispatch` and `--condition_storage`.
Unit commitment is relaxed to a linear problem (`--linearized_unit_commitment`), because PDLP and barrier cannot solve integer problems.
Gurobi uses the PyPSA-Eur default tolerances (`BarConvTol` 1e-5, `FeasibilityTol` and `OptimalityTol` 1e-6).
cuOpt checks the 2-norm of the whole residual vector, not each row, so its tolerances are set to match: no relative part, an absolute part of Gurobi's tolerance × √(number of constraints or variables), and the same relative gap (`match_gurobi_tolerances` in [test_solve.py](test_solve.py)).
Run it on the login node; it writes the model list to `logs/benchmark/` and submits one array job per solver:

```bash
bash submit-benchmark.sh                     # all 183 models: 366 Gurobi tasks, 366 cuOpt tasks
bash submit-benchmark.sh 'pypsa-de-elec-*'   # models that match a glob
GPU=A100 RUN_NAME=benchmark-a100 bash submit-benchmark.sh '*.nc' cuopt   # cuOpt on A100s, into results/benchmark-a100
```

Results go to `results/benchmark/`; each network stores its solver settings, runtime and status in `n.meta["benchmark"]`.
[analysis/compare_benchmark.py](analysis/compare_benchmark.py) compares every cuOpt run against Gurobi on the same model and costs, and writes a chart and a table.
Runs stopped before optimality, for example by the time limit, are compared using the last solution the solver returned, and the chart draws them as diamonds.
Dispatch and capacity are compared per country and carrier, because single assets with near-equal costs can swap output between them at no cost to the objective.
The table also gives the largest difference (`*_max_abs`, MWh and MW) and the share of country-carrier pairs within 1 MWh and 1 kW (`*_within_target`):

```bash
pixi run -e analyse python analysis/compare_benchmark.py   # analysis/figures/benchmark_comparison.{html,csv}
```

The `sync` environment wraps rsync for moving code to and results back from the cluster:

```bash
pixi run -e sync sync-send /scratch/htc/$USER/gpu-benchmark
pixi run -e sync sync-receive '/scratch/htc/$USER/gpu-benchmark/results/*'
```

`exclude-send.txt` and `exclude-receive.txt` control what each direction transfers — notably, models and results are not synced by default.

## Development

Pre-commit checks are managed with [lefthook](https://lefthook.dev) and run [ruff](https://docs.astral.sh/ruff/)
plus [nbstripout](https://github.com/kynan/nbstripout) on staged files:

```bash
pixi run -e lint lefthook install   # once, to register the git hook
pixi run lint                       # run all checks manually
```

## Licence

[MIT](LICENSES/MIT.txt) for code and [CC-BY-4.0](LICENSES/CC-BY-4.0.txt) for most other content.
See the SPDX headers and the REUSE.toml file for per-file specifics.
