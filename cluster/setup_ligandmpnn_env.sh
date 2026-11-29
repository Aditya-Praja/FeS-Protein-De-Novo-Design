#!/usr/bin/env bash
# One-time LigandMPNN setup on Della (login node, needs internet). Uses its own env so the pinned RFD3
# env is not touched. Revision matches LIGANDMPNN_REVISION in src/fes_wire/rfd3.py.
#   bash cluster/setup_ligandmpnn_env.sh
set -euo pipefail
REPO_DIR="${LIGANDMPNN_REPO:-$HOME/LigandMPNN}"
REV="26ec57ac976ade5379920dbd43c7f97a91cf82de"
module load anaconda3/2026.7
eval "$(conda shell.bash hook)"
[[ -d "$REPO_DIR/.git" ]] || git clone https://github.com/dauparas/LigandMPNN.git "$REPO_DIR"
git -C "$REPO_DIR" checkout "$REV"
conda env list | awk '{print $1}' | grep -qx ligandmpnn || conda create -y -n ligandmpnn python=3.11
conda activate ligandmpnn
pip install -r "$REPO_DIR/requirements.txt"
(cd "$REPO_DIR" && bash get_model_params.sh "./model_params")
CKPT="$REPO_DIR/model_params/ligandmpnn_v_32_010_25.pt"
[[ -f "$CKPT" ]] || { echo "Expected checkpoint missing: $CKPT (see $REPO_DIR/model_params)" >&2; exit 1; }
echo "Add to your shell:"
echo "  export LIGANDMPNN_REPO=$REPO_DIR"
echo "  export LIGANDMPNN_CHECKPOINT=$CKPT"
echo "  conda activate ligandmpnn   # run the driver with this env active"
