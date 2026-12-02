"""Run LigandMPNN sequence design on the ring/monomer contexts from `fes-wire prepare-mpnn-rings`.

Uses Foundry's bundled `mpnn` CLI, so it needs no extra environment beyond the pinned RFD3 env:
    foundry install ligandmpnn --checkpoint-dir ~/foundry_checkpoints

usage (repo root):
    python scripts/cluster/run_ligandmpnn.py --run-id et1_r10_o [--context ring|monomer] [--dry-run]

The coordinating Cys are held fixed and, for the ring context, the chains are tied as a homo-oligomer so all
subunits receive one sequence. Outputs land in <context>/future_sequences/: a .fa of sequences (with
LigandMPNN confidence and sequence-recovery in the headers) and per-sequence .cif structures.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-id", required=True)
parser.add_argument("--context", default="ring",
                    help="subfolder holding the prepared context: ring, monomer, or assembly (D-symmetric)")
parser.add_argument("--stage", default="ligandmpnn_ring_inputs", help="stage holding the prepared contexts")
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--batches", type=int, default=4, help="sequences per design = batch-size x batches")
parser.add_argument("--temperature", type=float, default=0.1)
parser.add_argument("--seed", type=int, default=111)
parser.add_argument("--resume", action="store_true",
                    help="skip designs that already have sequences, instead of redesigning them")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

checkpoint = os.environ.get(
    "LIGANDMPNN_CHECKPOINT", str(Path.home() / "foundry_checkpoints" / "ligandmpnn_v_32_010_25.pt")
)
executable = shutil.which("mpnn")
if not args.dry_run:
    if not executable:
        sys.exit("`mpnn` not on PATH. Activate the pinned RFD3 environment (it ships Foundry's mpnn CLI)")
    if not Path(checkpoint).is_file():
        sys.exit(f"Missing {checkpoint}. Run: foundry install ligandmpnn --checkpoint-dir ~/foundry_checkpoints")

pointer = json.loads(Path("runs", args.run_id, f"{args.stage}.json").read_text())
folder = Path(pointer["directory"])
candidates = json.loads((folder / "candidates.json").read_text())
if not candidates:
    sys.exit("No selected designs. Run `fes-wire select-rings` then `prepare-mpnn-rings` first")

failed = []
skipped = []
for item in candidates:
    design = item.get("design") or item["candidate"]
    context = folder / design / args.context
    constraints = json.loads((context / "constraints.json").read_text())
    structure = context / "assembly.pdb"
    out_dir = context / "future_sequences"
    # `mpnn` appends to its .fa, so a re-run over a populated directory silently doubles the records
    # (identical ones, since the seed is fixed). Resume skips finished designs; otherwise start clean.
    existing = sorted(out_dir.glob("*.fa")) if out_dir.is_dir() else []
    if existing and any(f.stat().st_size for f in existing):
        if args.resume:
            skipped.append(design)
            print(f"[{design}] {args.context}: already designed, skipping (--resume)", flush=True)
            continue
        if not args.dry_run:
            shutil.rmtree(out_dir)
    chains = sorted({label[0] for label in constraints["equivalent_positions"][0]})
    command = [
        executable or "mpnn",
        "--model_type", "ligand_mpnn",
        "--checkpoint_path", checkpoint,
        "--is_legacy_weights", "True",
        "--structure_path", str(structure),
        "--out_directory", str(out_dir),
        # Foundry's mpnn wants comma-separated residue ids, unlike the original tool's space-separated list
        "--fixed_residues", ",".join(constraints["fixed_residues"]),
        "--batch_size", str(args.batch_size),
        "--number_of_batches", str(args.batches),
        "--temperature", str(args.temperature),
        "--seed", str(args.seed),
    ]
    if len(chains) > 1:  # tie the subunits; a single-chain monomer context takes no symmetry argument
        command += ["--homo_oligomer_chains", json.dumps([chains])]
    print(
        f"[{design}] {args.context}: {len(constraints['fixed_residues'])} fixed residues, "
        f"chains {''.join(chains)}, {args.batch_size * args.batches} sequences",
        flush=True,
    )
    if args.dry_run:
        print("   ", " ".join(command)[:240], "...")
        continue
    out_dir.mkdir(parents=True, exist_ok=True)
    if subprocess.run(command, check=False).returncode:
        failed.append(design)

note = f" ({len(skipped)} skipped, already designed)" if skipped else ""
if args.dry_run:
    print("dry run only")
elif failed:
    print(f"FAILED for {len(failed)}/{len(candidates)}: {', '.join(failed)}{note}")
else:
    print(f"done: {len(candidates) - len(skipped)}/{len(candidates)} designs designed{note}; "
          f"sequences under {folder}/<design>/{args.context}/future_sequences")
sys.exit(1 if failed else 0)
