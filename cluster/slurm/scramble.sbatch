#!/usr/bin/env bash
# Scrambled-sequence control. Folds composition-matched scrambles of the project's BEST sequences through
# the identical rf3 call, to separate "the predictor recovers the design" from "the predictor returns the
# symmetric architecture for anything of this shape".
#
# The inputs are already written and committed (scripts/control_scramble.py made them), so this script only
# folds and scores. Submit from the repo root, with the pinned RFD3 env active:
#
#   sbatch cluster/slurm/scramble.sbatch
# If no conda env is active at submit time, pass it explicitly (job 19326078 died on exactly this):
#   sbatch --export=ALL,RFD3_ENV=$HOME/.conda/envs/rfd3_pinned cluster/slurm/scramble.sbatch
#
# One arm only: FES_ARM=c4_shuffle | c4_fixcys | d4_shuffle | d4_fixcys
#   sbatch --export=ALL,FES_ARM=c4_shuffle cluster/slurm/scramble.sbatch
#
# 18 folds total: 9 C4 (4 x 100 res, ~35 s each) and 9 D4 (8 x 60 res, ~50 s each), about 15 min with the
# four model loads. Do not add --partition: Della's submit filter rejects it.
#
# Pre-registered interpretation, fixed before the run (docs/analysis/fold_ledger.md and the project doc):
#   scrambles >= 8 A chain RMSD       -> the predictor responds to the designed sequence; validation holds
#   scrambles within ~2 A of designs  -> RF3 returns the architecture for almost anything; branch stops
#   in between                        -> that gap IS the effect size, and is the only claim available
#SBATCH --job-name=fes-scramble
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/scramble-%j.out
#SBATCH --error=logs/scramble-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"

# Env discovery. $RFD3_ENV wins, then the env active at submit time, then a scan for an env that actually
# carries the rf3 CLI. The scan exists because `sbatch` with no active conda env leaves CONDA_PREFIX empty
# and the job dies on line 1 of real work (job 19326078). Do NOT source configs/cluster/della.env to fix
# that: it names rfd3_fix, not the pinned env, and would silently fold with different weights.
# An env literally named *pinned* is preferred over any other match, for the same reason.
: "${RFD3_ENV:=${CONDA_PREFIX:-}}"
if [[ -z "${RFD3_ENV}" || ! -x "${RFD3_ENV}/bin/rf3" ]]; then
    candidates=()
    for root in "$HOME/.conda/envs" "$HOME/miniconda3/envs" "$HOME/anaconda3/envs" \
                "$HOME/miniforge3/envs" "${CONDA_ENVS_PATH:-/nonexistent}"; do
        [[ -d "$root" ]] || continue
        for env in "$root"/*; do
            [[ -x "$env/bin/rf3" ]] && candidates+=("$env")
        done
    done
    for env in "${candidates[@]:-}"; do
        [[ "$env" == *pinned* ]] && { RFD3_ENV="$env"; break; }
    done
    [[ -x "${RFD3_ENV:-/nonexistent}/bin/rf3" ]] || RFD3_ENV="${candidates[0]:-}"
    if [[ -n "${RFD3_ENV}" ]]; then
        echo "RFD3_ENV not set and no env active; using discovered $RFD3_ENV"
        [[ "$RFD3_ENV" == *pinned* ]] || echo "  WARNING: that is not the *pinned* env. Set RFD3_ENV explicitly if this is wrong." >&2
    fi
fi
if [[ -z "${RFD3_ENV:-}" || ! -x "${RFD3_ENV}/bin/rf3" ]]; then
    echo "No environment with an rf3 CLI found." >&2
    echo "Activate the pinned env before submitting, or pass it explicitly:" >&2
    echo "  sbatch --export=ALL,RFD3_ENV=\$HOME/.conda/envs/rfd3_pinned cluster/slurm/scramble.sbatch" >&2
    exit 2
fi
echo "RFD3_ENV: $RFD3_ENV"
export RFD3_ENV
export PATH="$RFD3_ENV/bin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# Same checkpoint discovery as scripts/cluster/validate_designs.py: two home conventions plus any
# foundry_checkpoints/ above the repo, because scratch is group-nested (/scratch/gpfs/<group>/<user>).
# A stale $RF3_CHECKPOINT wins over the scan, so it is reported rather than silently preferred.
if [[ -n "${RF3_CHECKPOINT:-}" && ! -f "${RF3_CHECKPOINT}" ]]; then
    echo "\$RF3_CHECKPOINT is set to ${RF3_CHECKPOINT} but that file does not exist." >&2
    echo "  \`unset RF3_CHECKPOINT\` to fall back to the directory scan." >&2
    exit 2
fi
if [[ -z "${RF3_CHECKPOINT:-}" ]]; then
    for d in "$HOME/foundry_checkpoints" "$HOME/.foundry/checkpoints" \
             "$(cd .. && pwd)/foundry_checkpoints" "$(cd ../.. && pwd)/foundry_checkpoints"; do
        [[ -d "$d" ]] || continue
        found=$(ls -1 "$d"/rf3*.ckpt 2>/dev/null | sort | tail -1 || true)
        [[ -n "$found" ]] && { RF3_CHECKPOINT="$found"; break; }
    done
fi
: "${RF3_CHECKPOINT:?No rf3*.ckpt found. See cluster/slurm/validate.sbatch for the foundry install line}"
export RF3_CHECKPOINT
echo "RF3 checkpoint: $RF3_CHECKPOINT"

# arm | run id | tag | context
ARMS=(
  "c4_shuffle|et1_r10_o|ring_deep_scramble|ring"
  "c4_fixcys|et1_r10_o|ring_deep_scramblefix|ring"
  "d4_shuffle|d4i_g14_len60_scale|assembly_shortlist_scramble|assembly"
  "d4_fixcys|d4i_g14_len60_scale|assembly_shortlist_scramblefix|assembly"
)

for spec in "${ARMS[@]}"; do
    IFS='|' read -r arm run tag context <<< "$spec"
    if [[ -n "${FES_ARM:-}" && "${FES_ARM}" != "$arm" ]]; then continue; fi
    inputs="runs/$run/validation/rf3_inputs_${tag}.json"
    if [[ ! -f "$inputs" ]]; then
        echo "MISSING $inputs -- regenerate with scripts/control_scramble.py" >&2
        exit 3
    fi
    echo
    echo "================ $arm : $(python3 -c "import json,sys;print(len(json.load(open('$inputs'))))") folds ================"
    rf3 fold "inputs=$inputs" \
        "out_dir=runs/$run/validation/predictions_${tag}" \
        "ckpt_path=$RF3_CHECKPOINT" skip_existing=True
    python scripts/compare_predictions.py --run-id "$run" --context "$context" --tag "$tag"
done

echo
echo "Scored CSVs are in docs/analysis/*_scramble*_validation.csv"
echo "Compare the chain_rmsd_A column against the designed sequences:"
echo "  C4 designs  job_00002 seq18/seq4/seq21 : 1.05 / 2.10 / 2.24 A"
echo "  D4 designs  job_00030 seq0/seq1/seq2   : 1.46 / 1.04 / 1.31 A"
