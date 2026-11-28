#!/usr/bin/env bash
# One-time environment setup for RFD3 inference on Della. Run on a LOGIN node (needs internet):
#   bash cluster/setup_della_env.sh
# Creates a clean conda env with the pinned Foundry revision, the packages fes_wire needs,
# and the RFD3 checkpoint. Re-running skips what already exists.
set -euo pipefail

ENV_NAME="${ENV_NAME:-rfd3_pinned}"
CKPT_DIR="${CKPT_DIR:-$HOME/foundry_checkpoints}"
# Must match REVISION in src/fes_wire/rfd3.py
FOUNDRY_REV="a13b299a05897b951ea28b65e977eebb984380bc"

module load anaconda3/2026.7
eval "$(conda shell.bash hook)"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -y -n "$ENV_NAME" python=3.12
fi
conda activate "$ENV_NAME"
python -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
    || { echo "Env $ENV_NAME is not Python 3.12" >&2; exit 1; }

# Clean env: let Foundry choose its own torch/CUDA build so the NVIDIA libraries stay consistent.
pip install "rc-foundry[rfd3] @ git+https://github.com/RosettaCommons/foundry.git@${FOUNDRY_REV}"
# Needed by src/fes_wire (not installed by Foundry)
pip install "biopython==1.85" PyYAML scipy networkx numpy matplotlib

mkdir -p "$CKPT_DIR"
[[ -f "$CKPT_DIR/rfd3_latest.ckpt" ]] || foundry install rfd3 --checkpoint-dir "$CKPT_DIR"

echo "---- verification ----"
PYTHONPATH="$PWD/src" python - <<PY
import json, torch, Bio
from importlib.metadata import distribution
import fes_wire.rfd3 as r
commit = json.loads(distribution("rc-foundry").read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == r.REVISION == "${FOUNDRY_REV}", (commit, r.REVISION)
print("torch", torch.__version__, "| cuda available here:", torch.cuda.is_available(), "(False is normal on a login node)")
print("rc-foundry commit OK:", commit)
print("Biopython", Bio.__version__)
PY
which rfd3
echo
echo "Add to your submit shell (or ~/.bashrc):"
echo "  export RFD3_ENV=$CONDA_PREFIX"
echo "  export RFD3_CHECKPOINT=$CKPT_DIR/rfd3_latest.ckpt"
