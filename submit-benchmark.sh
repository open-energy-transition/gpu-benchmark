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
#   DRY_RUN=1 bash submit-benchmark.sh           # print the sbatch commands without submitting
# This writes the model list to logs/benchmark/ and submits one array job per solver:
# Gurobi on the CPU partition (one task at a time, one licence) and cuOpt on GPUs of type GPU (default A40).
# Each solver gets one array per memory request. The request is MEM_MARGIN × (2 GB + slope × nodes × 8760 / hours),
# rounded up to 4 GB, with nodes and hours read from the model name (…-X-Yh.nc). The slopes, in GB per million
# node-snapshots, are upper bounds fitted to the peak memory of the benchmark-1800 runs.
# Gurobi arrays share a job name and wait for each other (--dependency=singleton), so only one uses the licence.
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
MEM_MARGIN="${MEM_MARGIN:-1.25}"
BENCH_TIME="${BENCH_TIME:-01:30:00}"
NODELIST="${NODELIST:-}"
MEM_SLOPES="gurobi-elec=70 gurobi-elec-uc=140 gurobi-sec=510 cuopt-elec=32 cuopt-elec-uc=42 cuopt-sec=90"

variants() {
    case "$1" in
        gurobi) VARIANTS=("--method barrier" "--method barrier --noisy_costs") ;;
        cuopt) VARIANTS=("--method pdlp" "--method pdlp --noisy_costs") ;;
        *) echo "Error: unknown solver '$1', expected gurobi or cuopt"; exit 1 ;;
    esac
}

mem_request() {
    basename "$2" .nc | awk -F- -v solver="$1" -v margin="${MEM_MARGIN}" -v slopes="${MEM_SLOPES}" '
        BEGIN { n = split(slopes, pairs, " "); for (i = 1; i <= n; i++) { split(pairs[i], kv, "="); slope[kv[1]] = kv[2] } }
        {
            uc = 0; for (i = 4; i < NF - 1; i++) if ($i == "uc") uc = 1
            key = solver "-" $3 (uc ? "-uc" : "")
            nodes = $(NF - 1); hours = $NF; sub(/h$/, "", hours)
            if (!(key in slope) || nodes !~ /^[0-9]+$/ || hours !~ /^[0-9]+$/) { print "Error: no memory rule for " $0 > "/dev/stderr"; exit 1 }
            gb = margin * (2 + slope[key] * nodes * 8760 / hours / 1e6)
            print 4 * int((gb + 3.999) / 4)
        }'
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

    COMMON=(--time="${BENCH_TIME}" -n1 --output="${LOG_DIR}/%x_%A_%a.out" --error="${LOG_DIR}/%x_%A_%a.err")
    for SOLVER in ${2:-gurobi cuopt}; do
        variants "${SOLVER}"
        while read -r MODEL; do
            echo "${MODEL}" >> "${MODEL_LIST%.txt}-${SOLVER}-$(mem_request "${SOLVER}" "${MODEL}")G.txt"
        done < "${MODEL_LIST}"
        for MEM in $(ls "${MODEL_LIST%.txt}-${SOLVER}-"*G.txt | sed -E 's/.*-([0-9]+)G\.txt$/\1/' | sort -n); do
            LIST="${MODEL_LIST%.txt}-${SOLVER}-${MEM}G.txt"
            N_TASKS=$(( $(wc -l < "${LIST}") * ${#VARIANTS[@]} ))
            case "${SOLVER}" in
                gurobi) RESOURCES=(--array="0-$(( N_TASKS - 1 ))%1" --dependency=singleton --partition=big --exclude="${BAD_NODES}" ${NODELIST:+--nodelist="${NODELIST}"} --cpus-per-task=8) ;;
                cuopt) RESOURCES=(--array="0-$(( N_TASKS - 1 ))" --partition=gpu --gpus=1 --constraint="${GPU}" --cpus-per-task=2) ;;
            esac
            echo "${SOLVER}: $(wc -l < "${LIST}") models at ${MEM}G"
            ${DRY_RUN:+echo} sbatch "${COMMON[@]}" "${RESOURCES[@]}" --export="ALL,MODEL_LIST=${LIST}" --mem="${MEM}G" \
                --job-name="gpu_benchmark-oet-${SOLVER}" "$0" "${SOLVER}"
        done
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
