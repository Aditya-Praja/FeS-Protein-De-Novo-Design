#!/usr/bin/env bash
# Submit prepared runs, one Slurm job per run, running that run's designs in sequence.
# The design count comes from the run's own jobs.json, so runs of any size work.
# usage (repo root, RFD3_ENV and RFD3_CHECKPOINT exported):  bash cluster/submit_runs.sh RUN_ID [RUN_ID ...]
# Optional: FES_RUN_TIME, FES_RUN_MEM, FES_RUN_CPUS for larger systems such as D4 (8 chains).
set -euo pipefail
: "${RFD3_ENV:?export RFD3_ENV}" "${RFD3_CHECKPOINT:?export RFD3_CHECKPOINT}"
mkdir -p logs
unset FES_PARTITION
for run in "$@"; do
    pointer="runs/$run/rfd_inputs.json"
    [[ -f "$pointer" ]] || { echo "No prepared inputs for $run (run fes-wire pre-rfd first)" >&2; exit 1; }
    total=$(python3 -c "
import json,pathlib
d=json.loads(pathlib.Path('$pointer').read_text())['directory']
print(len(json.loads(pathlib.Path(d,'jobs.json').read_text())))")
    echo "$run: $total designs"
    sbatch --job-name="fes-$run" --cpus-per-task="${FES_RUN_CPUS:-4}" --mem="${FES_RUN_MEM:-24G}" \
        --time="${FES_RUN_TIME:-00:20:00}" --array=0 \
        --export=ALL,FES_RUN_ID="$run",FES_CHUNK="$total",FES_TOTAL="$total" cluster/slurm/rfd3.sbatch
done
