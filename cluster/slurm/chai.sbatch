#!/usr/bin/env bash
# Chai-1 folding, as a second opinion on the D4 assembly question that RF3 cannot answer.
# One-time, on a LOGIN node (the weights download on first use, and compute nodes may have no outbound net):
#   python -m venv ~/.venvs/chai && source ~/.venvs/chai/bin/activate
#   pip install chai_lab==0.6.1
#   export CHAI_DOWNLOADS_DIR=/scratch/gpfs/JATKINSON/ap4801/chai_weights
#   chai-lab fold --help          # triggers the download; ~1 GB, do not put it in /home
# Chai-1 is a separate venv from the pinned RFD3 env on purpose: it pulls its own torch, and breaking
# rfd3_pinned would cost every result in this project.
#
# Submit from the repo root (do not pass --partition on Della):
#   Qualify it first, on crystal octamers:
#     sbatch --export=ALL,FES_CHAI_CONTROL=1,FES_ORDER=8 cluster/slurm/chai.sbatch
#   Only once that says QUALIFIED, score the designs:
#     sbatch --export=ALL,FES_INPUTS=runs/d4i_g14_len60_scale/validation/rf3_inputs_assembly.json \
#            cluster/slurm/chai.sbatch
#SBATCH --job-name=fes-chai
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
# Chai-1 is heavier than RF3 per fold; 40 min still wins backfill for a 3-structure control. Raise it with
# `sbatch --time=` when folding a whole design set. Do not add --partition: Della's submit filter rejects it.
#SBATCH --time=00:40:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/chai-%j.out
#SBATCH --error=logs/chai-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
: "${CHAI_ENV:=$HOME/.venvs/chai}"
[[ -x "$CHAI_ENV/bin/python" ]] || { echo "No venv at $CHAI_ENV; set CHAI_ENV or create it (see header)" >&2; exit 2; }
export PATH="$CHAI_ENV/bin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${CHAI_DOWNLOADS_DIR:=/scratch/gpfs/JATKINSON/ap4801/chai_weights}"
export CHAI_DOWNLOADS_DIR
command -v chai-lab >/dev/null || command -v chai >/dev/null || { echo "chai not in $CHAI_ENV" >&2; exit 2; }

if [[ -n "${FES_CHAI_CONTROL:-}" ]]; then
    # Qualification run. Chai must recover crystal assemblies of this symmetry MSA-free before any design
    # is judged by it -- the same bar RF3 was held to, and failed at 8 chains.
    python scripts/control_native_oligomer.py --order "${FES_ORDER:-8}" --engine chai
    exit $?
fi

: "${FES_INPUTS:?Set FES_INPUTS to an rf3_inputs_*.json, or FES_CHAI_CONTROL=1 to qualify Chai first}"
out="${FES_OUT:-$(dirname "$FES_INPUTS")/predictions_chai}"
python scripts/chai_engine.py --inputs "$FES_INPUTS" --out "$out"
