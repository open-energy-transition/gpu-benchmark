#!/bin/bash

# SPDX-FileCopyrightText: 2026 open-energy-transition/gpu-benchmark contributors
# SPDX-FileCopyrightText: 2026 open-energy-transition/gpu-benchmark contributors
#
# SPDX-License-Identifier: MIT

#SBATCH --job-name=gpu_benchmark-cpu
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --array=0-11%1
#SBATCH --time=01:30:00
#SBATCH --partition=big
#SBATCH --exclude=htc-cmp[008,010,126,138,302,303,306,312,314]
#SBATCH --mem=60G
#SBATCH -n1

# Usage: sbatch submit-cpu.sh gurobi
#        sbatch --array=0-11 submit-cpu.sh highs
# The default "%1" runs one task at a time, since only one Gurobi licence can be in use at once.
# HiGHS needs no licence, so override the array to run its tasks in parallel.
SOLVER="${1:?Error: pass the solver, gurobi or highs}"
case "${SOLVER}" in
    gurobi) SOLVER_ARGS="gurobi --dump_mps" ;;
    highs) SOLVER_ARGS="highs" ;;
    *) echo "Error: unknown solver '${SOLVER}', expected gurobi or highs"; exit 1 ;;
esac

export PATH="${HOME}/.pixi/bin:${PATH}"
cd "/scratch/htc/${USER}/gpu-benchmark" || { echo "Error: failed to cd to /scratch/htc/${USER}/gpu-benchmark"; exit 1; }

# Build the full matrix of commands: model x conditioning x scaling.
# Keep the array directive above in sync with the number of commands generated
# (currently 2 models x 3 conditionings x 2 scalings = 12, i.e. 0-11).
MODELS=("dispatch" "redispatch")
CONDITIONS=("" "--condition_dispatch" "--condition_dispatch --condition_storage")
SCALINGS=("" "--scale")

CMDS=()
for model in "${MODELS[@]}"; do
    for condition in "${CONDITIONS[@]}"; do
        for scaling in "${SCALINGS[@]}"; do
            CMDS+=("pixi run -e cpu python test_solve.py ${SOLVER_ARGS} models/${model}_2030.nc --custom_constraints ${model} ${condition} ${scaling}")
        done
    done
done

if [[ ${SLURM_ARRAY_TASK_ID} -ge ${#CMDS[@]} ]]; then
    echo "Error: no command defined for SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
    exit 1
fi
CMD="${CMDS[${SLURM_ARRAY_TASK_ID}]}"

echo "Running task ${SLURM_ARRAY_TASK_ID}: ${CMD}"

eval "${CMD}"
