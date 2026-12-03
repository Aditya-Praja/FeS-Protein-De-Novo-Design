#!/usr/bin/env bash
# RF3 structure prediction of LigandMPNN-designed sequences, to test they fold back to the designed ring.
# One-time, and note the checkpoint is ~3 GB so /home may be too small:
#   foundry install rf3 --checkpoint-dir "$(git rev-parse --show-toplevel)/../foundry_checkpoints"
# Do not export RF3_CHECKPOINT: it overrides the search and a stale value is the usual cause of
# "No RF3 checkpoint found". Scratch is group-nested (/scratch/gpfs/<group>/<user>), so the old
# /scratch/gpfs/$USER path here was wrong; validate_designs.py now derives it from the repo location.
# Submit from the repo root (do not pass --partition on Della):
#   C4 ring:  sbatch --export=ALL,FES_RUN_ID=et1_r10_o cluster/slurm/validate.sbatch
#   Native D4 control (FES_CONTROL=1 ignores every other FES_* variable):
#             sbatch --export=ALL,FES_CONTROL=1 cluster/slurm/validate.sbatch
#   D4 stack: sbatch --export=ALL,FES_RUN_ID=d4i_g14_len60_scale,FES_CONTEXT=assembly,\
#                FES_STAGE=ligandmpnn_dihedral_inputs,FES_ORDER=8,FES_DESIGNS=job_00049,job_00016 \
#                cluster/slurm/validate.sbatch
# Optional: FES_TOP (sequences per design, default 4), FES_BOND_CYS=1 to declare Cys SG-Fe coordination.
# Activate the pinned env first; RFD3_ENV defaults to $CONDA_PREFIX. Do not source della.env for this:
# it names the rfd3_fix env, not the pinned one.
# FES_ORDER must match the assembly: 4 for a C4 ring, 8 for a D4 stack. The default of 4 would silently
# fold a four-chain ring from an eight-chain design.
#SBATCH --job-name=fes-validate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# ~5 min per 480-residue fold on an A100 (CPU takes ~30, and would not fit). A short request wins
# backfill; raise it with `sbatch --time=` if you fold many designs at once. Do not add --partition:
# Della's submit filter rejects it and routes from --gres/--constraint/--time instead.
#SBATCH --time=00:40:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/validate-%j.out
#SBATCH --error=logs/validate-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
# FES_RUN_ID is required only for the design path. The control has no run id, so this check must come
# AFTER the control branch below -- it sat here and made the documented FES_CONTROL=1 command impossible
# (job 18899065 died on it).
# Default to the conda env active at submit time: being inside it does not set RFD3_ENV, and
# configs/cluster/della.env names a different env (rfd3_fix) than the pinned one. The rf3 check
# below catches a wrong guess straight away, so the fallback cannot silently use the wrong env.
: "${RFD3_ENV:=${CONDA_PREFIX:-}}"
: "${RFD3_ENV:?Set RFD3_ENV to the pinned inference environment, or activate it before submitting}"
[[ -x "$RFD3_ENV/bin/rf3" ]] || { echo "No rf3 CLI in $RFD3_ENV" >&2; exit 2; }
export PATH="$RFD3_ENV/bin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# The native-oligomer control is a different script with no run id: it answers whether RF3 can recover any
# real assembly of this symmetry under these conditions, so it must run the same `rf3 fold` call and stop.
# FES_ORDER selects the branch: 4 for the C4 ring controls, 8 for the D4 octamers. It was ignored here
# before, so FES_ORDER=4 silently ran the D4 set.
# Natives must already be cached: compute nodes have no outbound DNS. On a login node, first run
#   python scripts/control_native_oligomer.py --order 4 --prepare-only
if [[ -n "${FES_CONTROL:-}" ]]; then
    python scripts/control_native_oligomer.py --order "${FES_ORDER:-8}" --engine "${FES_ENGINE:-rf3}"
    exit $?
fi
: "${FES_RUN_ID:?Set FES_RUN_ID}"
context="${FES_CONTEXT:-ring}"
args=(--run-id "$FES_RUN_ID" --top "${FES_TOP:-4}" --context "$context" --order "${FES_ORDER:-4}")
# Plain `[[ ... ]] && args+=(...)` under `set -e` is a trap: the list returns non-zero when the test fails.
if [[ -n "${FES_STAGE:-}" ]]; then args+=(--stage "$FES_STAGE"); fi
if [[ -n "${FES_DESIGNS:-}" ]]; then args+=(--designs "$FES_DESIGNS"); fi
if [[ -n "${FES_BOND_CYS:-}" ]]; then args+=(--bond-cys); context="${context}_bonded"; fi
# FES_TAG separates variants that share a context. Without it, two jobs on one run collide: rf3 runs with
# skip_existing=True, so the second finds the first's structures by name and folds nothing, and the
# comparison then scores the wrong geometry. Required for anything run beside an existing result.
compare=(--run-id "$FES_RUN_ID" --context "$context")
if [[ -n "${FES_TAG:-}" ]]; then args+=(--tag "$FES_TAG"); compare+=(--tag "$FES_TAG"); fi

python scripts/cluster/validate_designs.py "${args[@]}"
python scripts/compare_predictions.py "${compare[@]}"
