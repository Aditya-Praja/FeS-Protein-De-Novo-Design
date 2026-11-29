#!/usr/bin/env bash
# LigandMPNN sequence design for one run's selected rings. Submit from the repo root:
#   sbatch --export=ALL,FES_RUN_ID=et1_r10_o cluster/slurm/ligandmpnn.sbatch
# Needs LIGANDMPNN_REPO and LIGANDMPNN_CHECKPOINT exported; do not pass --partition on Della.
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
: "${FES_RUN_ID:?Set FES_RUN_ID}" "${LIGANDMPNN_REPO:?}" "${LIGANDMPNN_CHECKPOINT:?}"
module load anaconda3/2026.7
eval "$(conda shell.bash hook)"
conda activate ligandmpnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/cluster/run_ligandmpnn.py --run-id "$FES_RUN_ID" --context "${FES_MPNN_CONTEXT:-ring}"
