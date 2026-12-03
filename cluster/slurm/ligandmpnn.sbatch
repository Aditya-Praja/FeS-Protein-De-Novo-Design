#!/usr/bin/env bash
# LigandMPNN sequence design for one run's selected rings, using Foundry's mpnn CLI in the pinned RFD3 env.
# One-time:  foundry install ligandmpnn --checkpoint-dir ~/foundry_checkpoints
# Submit from the repo root (do not pass --partition on Della):
#   sbatch --export=ALL,FES_RUN_ID=et1_r10_o cluster/slurm/ligandmpnn.sbatch
# Optional: FES_MPNN_CONTEXT=monomer to design a single chain instead of the tied ring.
#SBATCH --job-name=fes-ligandmpnn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/ligandmpnn-%j.out
#SBATCH --error=logs/ligandmpnn-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
: "${FES_RUN_ID:?Set FES_RUN_ID}"
# Same fallback as validate.sbatch: being inside the conda env does not set RFD3_ENV, and
# configs/cluster/della.env names a different env (rfd3_fix) than the pinned one.
: "${RFD3_ENV:=${CONDA_PREFIX:-}}"
: "${RFD3_ENV:?Set RFD3_ENV to the pinned inference environment, or activate it before submitting}"
[[ -x "$RFD3_ENV/bin/mpnn" ]] || { echo "No mpnn CLI in $RFD3_ENV" >&2; exit 2; }
export PATH="$RFD3_ENV/bin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/cluster/run_ligandmpnn.py --run-id "$FES_RUN_ID" --context "${FES_MPNN_CONTEXT:-ring}"
