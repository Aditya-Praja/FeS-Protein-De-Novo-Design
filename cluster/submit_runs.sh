#!/usr/bin/env bash
# Submit prepared 5-design test runs, one Slurm job per run (all 5 designs in sequence).
# Optional: FES_RUN_TIME=00:40:00 for larger systems such as D4 (8 chains).
# usage (repo root, RFD3_ENV and RFD3_CHECKPOINT exported):  bash cluster/submit_runs.sh RUN_ID [RUN_ID ...]
set -euo pipefail
: "${RFD3_ENV:?export RFD3_ENV}" "${RFD3_CHECKPOINT:?export RFD3_CHECKPOINT}"
mkdir -p logs
unset FES_PARTITION
for run in "$@"; do
    sbatch --job-name="fes-$run" --cpus-per-task=4 --mem=24G --time="${FES_RUN_TIME:-00:20:00}" --array=0 \
        --export=ALL,FES_RUN_ID="$run",FES_CHUNK=5,FES_TOTAL=5 cluster/slurm/rfd3.sbatch
done
