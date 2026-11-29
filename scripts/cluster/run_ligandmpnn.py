"""Run LigandMPNN on the ring (or monomer) contexts prepared by `fes-wire prepare-mpnn-rings`.

usage (repo root; LIGANDMPNN_REPO and LIGANDMPNN_CHECKPOINT exported):
  python scripts/cluster/run_ligandmpnn.py --run-id et1_r10_o [--context ring|monomer] [--dry-run]

Reads each design's constraints.json (fixed Cys residues, symmetry-tied positions), adds sampling settings and
runs run.py once per design. Sequences are written to <context folder>/future_sequences/seqs/*.fa.
Designs are designed with all four chains tied, so the four chains of a ring get identical sequences.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-id", required=True)
parser.add_argument("--context", choices=["ring", "monomer"], default="ring")
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--batches", type=int, default=4, help="sequences per design = batch-size x batches")
parser.add_argument("--temperature", type=float, default=0.1)
parser.add_argument("--seed", type=int, default=111)
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

repo, checkpoint = os.environ.get("LIGANDMPNN_REPO"), os.environ.get("LIGANDMPNN_CHECKPOINT")
if not args.dry_run and not (repo and checkpoint and Path(checkpoint).is_file() and (Path(repo) / "run.py").is_file()):
    sys.exit("Set LIGANDMPNN_REPO (clone containing run.py) and LIGANDMPNN_CHECKPOINT (an existing .pt file)")
repo = repo or "${LIGANDMPNN_REPO}"
checkpoint = checkpoint or "${LIGANDMPNN_CHECKPOINT}"

pointer = json.loads(Path("runs", args.run_id, "ligandmpnn_ring_inputs.json").read_text())
folder = Path(pointer["directory"])
candidates = json.loads((folder / "candidates.json").read_text())
if not candidates:
    sys.exit("No selected designs. Run `fes-wire select-rings` and `prepare-mpnn-rings` first")
failed = 0
for item in candidates:
    constraints = json.loads((folder / item["design"] / args.context / "constraints.json").read_text())
    command = [
        x.replace("${LIGANDMPNN_REPO}", repo).replace("${LIGANDMPNN_CHECKPOINT}", checkpoint)
        for x in constraints["command_argv"]
    ]
    command[0] = sys.executable  # same interpreter as this script
    command += [
        "--batch_size", str(args.batch_size),
        "--number_of_batches", str(args.batches),
        "--temperature", str(args.temperature),
        "--seed", str(args.seed),
    ]
    print(f"[{item['design']}] {len(constraints['fixed_residues'])} fixed residues, "
          f"{len(constraints['equivalent_positions'])} tied position groups", flush=True)
    if args.dry_run:
        print("   ", " ".join(command)[:260], "...")
        continue
    failed += subprocess.run(command, check=False).returncode != 0
print(f"done: {len(candidates) - failed}/{len(candidates)} designs ran" if not args.dry_run else "dry run only")
sys.exit(1 if failed else 0)
