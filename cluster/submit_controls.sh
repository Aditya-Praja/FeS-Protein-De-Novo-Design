#!/usr/bin/env bash
# Submit the five RFD3 control runs (5 designs each, one Slurm job per run) so only 5 jobs enter the queue.
# usage (from the repo root, with RFD3_ENV and RFD3_CHECKPOINT exported):  bash cluster/submit_controls.sh
set -euo pipefail
: "${RFD3_ENV:?export RFD3_ENV}" "${RFD3_CHECKPOINT:?export RFD3_CHECKPOINT}"
mkdir -p logs
unset FES_PARTITION
for run in ctrl1_mono_f2 ctrl2_mono_f0 ctrl3_r25_f2 ctrl4_r25_f0 ctrl5_len150_f2; do
    sbatch --job-name="fes-$run" --cpus-per-task=4 --mem=24G --time=00:20:00 --array=0 \
        --export=ALL,FES_RUN_ID="$run",FES_CHUNK=5,FES_TOTAL=5 cluster/slurm/rfd3.sbatch
done
