#!/usr/bin/env bash
# RF3 structure prediction of LigandMPNN-designed sequences, to test they fold back to the designed ring.
# One-time:  foundry install rf3 --checkpoint-dir ~/foundry_checkpoints
# Submit from the repo root (do not pass --partition on Della):
#   sbatch --export=ALL,FES_RUN_ID=et1_r10_o cluster/slurm/validate.sbatch
# Optional: FES_TOP=4 sequences per design.
#SBATCH --job-name=fes-validate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/validate-%j.out
#SBATCH --error=logs/validate-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
: "${FES_RUN_ID:?Set FES_RUN_ID}"
: "${RFD3_ENV:?Set RFD3_ENV to the pinned inference environment}"
[[ -x "$RFD3_ENV/bin/rf3" ]] || { echo "No rf3 CLI in $RFD3_ENV" >&2; exit 2; }
export PATH="$RFD3_ENV/bin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/cluster/validate_designs.py --run-id "$FES_RUN_ID" --top "${FES_TOP:-4}"
python scripts/compare_predictions.py --run-id "$FES_RUN_ID"
