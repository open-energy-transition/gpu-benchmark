#!/bin/bash

# SPDX-FileCopyrightText: 2026 open-energy-transition/gpu-benchmark contributors
#
# SPDX-License-Identifier: MIT

# Usage, on the login node:
#   bash submit-benchmark.sh                     # all models
#   bash submit-benchmark.sh 'pypsa-de-elec-*'   # models that match a glob
#   bash submit-benchmark.sh 'a.nc b-*.nc'       # models that match any of several globs, separated by spaces
#   bash submit-benchmark.sh '*.nc' gurobi       # one solver only
#   GPU=A100 RUN_NAME=benchmark-a100 bash submit-benchmark.sh '*.nc' cuopt   # another GPU type, results kept apart
# This writes the model list to logs/benchmark/ and submits one array job per solver:
# Gurobi on the CPU partition (one task at a time, one licence) and cuOpt on GPUs of type GPU (default A40).
# Gurobi uses barrier and cuOpt uses PDLP. No run uses crossover.
# Each variant runs with and without noisy costs.
# Slurm then runs this script again for each task, with the solver, the model list and SLURM_ARRAY_TASK_ID set.

set -euo pipefail

REPO="/scratch/htc/${USER}/gpu-benchmark"
MODEL_DIR="/scratch/htc/oet/pypsa-benchmark-networks"
GPU="${GPU:-A40}"
RUN_NAME="${RUN_NAME:-benchmark}"
OUTPUT_DIR="results/${RUN_NAME}"
LOG_DIR="logs/${RUN_NAME}"
BAD_NODES="htc-cmp[008,010,126,138,302,303,306,312,314]"

variants() {
    case "$1" in
        gurobi) VARIANTS=("--method barrier" "--method barrier --noisy_costs") ;;
        cuopt) VARIANTS=("--method pdlp" "--method pdlp --noisy_costs") ;;
        *) echo "Error: unknown solver '$1', expected gurobi or cuopt"; exit 1 ;;
    esac
}

export PATH="${HOME}/.pixi/bin:${PATH}"
cd "${REPO}"

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    read -ra GLOBS <<< "${1:-*.nc}"
    mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
    MODEL_LIST="${REPO}/${LOG_DIR}/models-$(date +%Y%m%d-%H%M%S).txt"
    # Smallest files first, so that results come in early.
    for GLOB in "${GLOBS[@]}"; do
        find "${MODEL_DIR}" -maxdepth 1 -name "${GLOB}" -printf "%s %p\n"
    done | sort -n | cut -d" " -f2 > "${MODEL_LIST}"
    N_MODELS=$(wc -l < "${MODEL_LIST}")
    [[ ${N_MODELS} -gt 0 ]] || { echo "Error: no model matches ${GLOBS[*]} in ${MODEL_DIR}"; exit 1; }
    echo "Model list: ${MODEL_LIST} (${N_MODELS} models)"

    COMMON=(--export="ALL,MODEL_LIST=${MODEL_LIST}" --time=01:30:00 -n1
            --output="${LOG_DIR}/%x_%A_%a.out" --error="${LOG_DIR}/%x_%A_%a.err")
    for SOLVER in ${2:-gurobi cuopt}; do
        variants "${SOLVER}"
        N_TASKS=$(( N_MODELS * ${#VARIANTS[@]} ))
        case "${SOLVER}" in
            gurobi) RESOURCES=(--array="0-$(( N_TASKS - 1 ))%1" --partition=big --exclude="${BAD_NODES}" --cpus-per-task=8 --mem=64G) ;;
            cuopt) RESOURCES=(--array="0-$(( N_TASKS - 1 ))" --partition=gpu --gpus=1 --constraint="${GPU}" --cpus-per-task=2 --mem=16G) ;;
        esac
        sbatch "${COMMON[@]}" "${RESOURCES[@]}" --job-name="gpu_benchmark-oet-${SOLVER}" "$0" "${SOLVER}"
    done
    exit 0
fi

SOLVER="${1:?Error: pass the solver, gurobi or cuopt}"
variants "${SOLVER}"
case "${SOLVER}" in
    gurobi) ENV="cpu" ;;
    cuopt) ENV="cuopt"; nvidia-smi -L ;;
esac

mapfile -t MODELS < "${MODEL_LIST:?Error: MODEL_LIST is not set}"
MODEL="${MODELS[$(( SLURM_ARRAY_TASK_ID / ${#VARIANTS[@]} ))]}"
VARIANT="${VARIANTS[$(( SLURM_ARRAY_TASK_ID % ${#VARIANTS[@]} ))]}"

CMD="pixi run -e ${ENV} python test_solve.py ${SOLVER} ${MODEL} --linearized_unit_commitment --log_dir ${LOG_DIR} --output_dir ${OUTPUT_DIR} ${VARIANT}"
echo "Node: $(hostname). Running task ${SLURM_ARRAY_TASK_ID}: ${CMD}"
eval "${CMD}"
