"""Fold LigandMPNN-designed sequences with RF3 and check they return to the designed ring.

This is the independent test of the geometric pipeline: the prediction starts from sequence plus the
Fe2S2 composition, with no structural template, so it does not see the designed backbone.

usage (repo root, pinned RFD3 env active):
  foundry install rf3 --checkpoint-dir ~/foundry_checkpoints        # one-time
  python scripts/cluster/validate_designs.py --run-id et1_r10_o [--top 4] [--prepare-only]

For each design it takes the best `--top` sequences by LigandMPNN confidence, writes one RF3 input JSON
per run, and calls `rf3 fold`. Predictions land in runs/<run>/validation/<stage hash>/predictions/.
Compare them with scripts/compare_predictions.py.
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
                    help="prepared context: ring, monomer, or assembly (D-symmetric; use --order 8 for D4)")
parser.add_argument("--stage", default="ligandmpnn_ring_inputs")
parser.add_argument("--top", type=int, default=4, help="sequences per design, best confidence first")
parser.add_argument("--designs", default="",
                    help="comma-separated design ids to fold (default: every design in candidates.json)")
parser.add_argument("--order", type=int, default=4, help="protein chains per ring")
parser.add_argument("--bond-cys", action="store_true",
                    help="declare Cys SG-Fe coordination bonds instead of letting RF3 place the cluster unaided")
parser.add_argument("--tag", default="",
                    help="output name, overriding the context. Two runs that share a tag share a predictions "
                         "directory, and rf3 is called with skip_existing=True, so the second silently "
                         "re-scores the first's structures: job_00049 at --order 4 would reuse the 8-chain "
                         "predictions already in predictions_assembly/. Give every variant its own tag.")
parser.add_argument("--prepare-only", action="store_true", help="write the RF3 input JSON and stop")
args = parser.parse_args()

CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def read_fasta(path):
    """[(header, sequence)] from a LigandMPNN FASTA; the first record is the input sequence."""
    records, name, chunks = [], None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(chunks)))
            name, chunks = line[1:], []
        elif line.strip():
            chunks.append(line.strip())
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def confidence(header):
    for field in header.split(","):
        key, _, value = field.partition("=")
        if key.strip() == "confidence":
            return float(value)
    return float("nan")


pointer = json.loads(Path("runs", args.run_id, f"{args.stage}.json").read_text())
folder = Path(pointer["directory"])
candidates = json.loads((folder / "candidates.json").read_text())

wanted = {d.strip() for d in args.designs.split(",") if d.strip()}
if wanted:
    known = {item.get("design") or item["candidate"] for item in candidates}
    missing = wanted - known
    if missing:
        sys.exit(f"Not in {folder}/candidates.json: {', '.join(sorted(missing))}")

entries, index = [], []
for item in candidates:
    design = item.get("design") or item["candidate"]
    if wanted and design not in wanted:
        continue
    context = folder / design / args.context
    fasta = context / "future_sequences" / "assembly.fa"
    if not fasta.is_file():
        print(f"  skipping {design}: no sequences yet ({fasta})", file=sys.stderr)
        continue
    constraints = json.loads((context / "constraints.json").read_text())
    fixed = constraints["fixed_residues"]
    records = [r for r in read_fasta(fasta) if "sequence_recovery" in r[0]]  # drop the input record
    records.sort(key=lambda r: -confidence(r[0]))
    n_chains = len({label[0] for label in constraints["equivalent_positions"][0]})
    for rank, (header, sequence) in enumerate(records[: args.top]):
        # The tied chains repeat one sequence; take a single subunit back out.
        subunit = sequence[: len(sequence) // n_chains] if n_chains > 1 else sequence
        protein_chains = list(CHAINS[: args.order])
        ligand_chains = list(CHAINS[args.order : 2 * args.order])
        name = f"{design}__seq{rank}"
        entry = {
            "name": name,
            "components": [
                {"seq": subunit, "chain_id": protein_chains},
                {"ccd_code": "FES", "chain_id": ligand_chains},
            ],
        }
        if args.bond_cys:
            positions = sorted(int(label[1:]) for label in fixed if label[0] == protein_chains[0])
            entry["bonds"] = [
                [f"{chain}/CYS/{position}/SG", f"{ligand}/FES/1/{'FE1' if n < 2 else 'FE2'}"]
                for chain, ligand in zip(protein_chains, ligand_chains)
                for n, position in enumerate(positions)
            ]
        entries.append(entry)
        index.append(dict(name=name, design=design, rank=rank, header=header,
                          subunit_length=len(subunit), confidence=confidence(header)))

if not entries:
    sys.exit("No designed sequences found. Run scripts/cluster/run_ligandmpnn.py first")

out = Path("runs", args.run_id, "validation")
out.mkdir(parents=True, exist_ok=True)
# A bonded run must not share a directory with an unbonded one: rf3 is called with skip_existing=True,
# so it would skip every structure by name and the comparison would re-read the unbonded results.
tag = args.tag or (f"{args.context}_bonded" if args.bond_cys else args.context)
inputs_path, index_path = out / f"rf3_inputs_{tag}.json", out / f"rf3_index_{tag}.json"
inputs_path.write_text(json.dumps(entries, indent=1))
index_path.write_text(json.dumps(index, indent=1))
print(f"{len(entries)} sequences from {len(candidates)} designs -> {inputs_path}"
      + ("  [Cys-Fe bonds declared]" if args.bond_cys else ""))
if args.prepare_only:
    sys.exit(0)

# foundry names the file e.g. rf3_foundry_01_24_latest_remapped.ckpt, but installs it under whichever
# --checkpoint-dir it was given. This repo uses two conventions (configs/cluster/della.env points at
# ~/.foundry/checkpoints, cluster/setup_della_env.sh at ~/foundry_checkpoints), so look in both.
def checkpoint_dirs():
    """Home conventions, plus any foundry_checkpoints/ above the repo (clusters nest scratch per group,
    e.g. /scratch/gpfs/<group>/<user>, so the location cannot be guessed from $USER alone)."""
    dirs = [Path.home() / "foundry_checkpoints", Path.home() / ".foundry" / "checkpoints"]
    for ancestor in Path.cwd().resolve().parents:
        dirs.append(ancestor / "foundry_checkpoints")
        if ancestor == Path(ancestor.root):
            break
    seen, unique = set(), []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique


CHECKPOINT_DIRS = checkpoint_dirs()
checkpoint = os.environ.get("RF3_CHECKPOINT", "")
if not checkpoint:
    found = sorted(p for directory in CHECKPOINT_DIRS for p in directory.glob("rf3*.ckpt"))
    checkpoint = str(found[-1]) if found else ""
if not checkpoint or not Path(checkpoint).is_file():
    # A stale $RF3_CHECKPOINT wins over the scan, so say so: otherwise the scan looks like the failure
    # and the listed directories look innocent even when one of them holds the checkpoint.
    env_note = ""
    if os.environ.get("RF3_CHECKPOINT"):
        env_note = (f"\n$RF3_CHECKPOINT is set to {os.environ['RF3_CHECKPOINT']}\n"
                    "  -- that file does not exist, and it is used in preference to the search below.\n"
                    "  `unset RF3_CHECKPOINT` to fall back to the directory scan.\n")
    searched = "\n".join(f"  {d}" + ("" if d.is_dir() else "   (no such directory)")
                         for d in CHECKPOINT_DIRS if d.is_dir() or d.parent.is_dir())
    writable = next((a for a in Path.cwd().resolve().parents if os.access(a, os.W_OK)), Path.home())
    sys.exit(
        f"No RF3 checkpoint found.{env_note}\nSearched:\n{searched}\n\n"
        "If it is installed elsewhere:\n"
        "  find ~ $(df --output=target . | tail -1) -name 'rf3*.ckpt' -size +1G 2>/dev/null\n"
        "  export RF3_CHECKPOINT=/path/to/rf3_*.ckpt\n\n"
        f"To install it (~3 GB; this directory is writable and on the same filesystem as the repo):\n"
        f"  foundry install rf3 --checkpoint-dir {writable}/foundry_checkpoints"
    )
print(f"RF3 checkpoint: {checkpoint}", flush=True)
if not shutil.which("rf3"):
    sys.exit("`rf3` not on PATH. Activate the pinned RFD3 environment")
predictions = out / f"predictions_{tag}"
command = ["rf3", "fold", f"inputs={inputs_path}", f"out_dir={predictions}",
           f"ckpt_path={checkpoint}", "skip_existing=True"]
print(" ".join(command), flush=True)
sys.exit(subprocess.run(command, check=False).returncode)
