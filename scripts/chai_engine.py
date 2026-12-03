"""Fold this project's RF3 input JSONs with Chai-1 instead, so both predictors consume one input format.

Why a second predictor at all: `scripts/control_native_oligomer.py --order 8` established that RF3 recovers
only 1 of 3 crystal D4 octamers template-free and MSA-free, and scores that one at iptm 0.37 -- the same band
as every design. iptm and assembly RMSD therefore cannot gate the D4 branch in either direction. Chai-1 is the
one model with published support for MSA-free MULTIMER prediction (70.7% success without MSAs against 78.8%
with, average TM-score 0.94), which is the narrow requirement here: de novo designs have no homologues, so an
MSA-based predictor cannot help even in principle.

Chai-1 must pass the same qualification before any design is judged by it:
    python scripts/control_native_oligomer.py --order 8 --engine chai

Install (Linux + CUDA GPU + Python >= 3.10; pin the version, the Python API moves between releases):
    pip install chai_lab==0.6.1
    export CHAI_DOWNLOADS_DIR=/scratch/gpfs/JATKINSON/ap4801/chai_weights   # ~1 GB, not /home
Weights download on first run, so run it once on a login node before submitting to a compute node.

usage (repo root):
    python scripts/chai_engine.py --inputs runs/d4i_g14_len60_scale/validation/rf3_inputs_assembly.json \\
        --out runs/d4i_g14_len60_scale/validation/predictions_assembly_chai

Writes one FASTA per entry and lays predictions out as <out>/<name>/<name>_model.cif, matching the RF3 tree so
scripts/compare_predictions.py reads either without changes.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

# The documented Chai-1 FASTA accepts a ligand as either a SMILES string or a 3-letter CCD code, which is why
# FES is expressible at all: a [2Fe-2S] cluster has no sensible SMILES. Whether Chai-1's CCD table covers FES
# specifically is unverified -- the control run is what checks it, and a missing code fails loudly there
# rather than silently producing an apo prediction.
LIGAND_AS_CCD = True


def to_fasta(entry):
    """One Chai-1 FASTA from an RF3-style entry: {name, components:[{seq,chain_id}|{ccd_code,chain_id}]}."""
    lines = []
    for component in entry["components"]:
        chain_ids = component["chain_id"]
        chain_ids = chain_ids if isinstance(chain_ids, list) else [chain_ids]
        for chain in chain_ids:
            if "seq" in component:
                lines.append(f">protein|name=chain-{chain}")
                lines.append(component["seq"])
            elif "ccd_code" in component:
                if not LIGAND_AS_CCD:
                    raise SystemExit("No SMILES fallback: a [2Fe-2S] cluster has no usable SMILES")
                lines.append(f">ligand|name=lig-{chain}")
                lines.append(component["ccd_code"])
            else:
                raise SystemExit(f"Component in {entry['name']} has neither seq nor ccd_code")
    return "\n".join(lines) + "\n"


def executable():
    """Chai ships as `chai-lab`; the seoklab fork installs it as `chai`. Accept either."""
    for name in ("chai-lab", "chai"):
        if shutil.which(name):
            return name
    sys.exit("Neither `chai-lab` nor `chai` is on PATH. Install with: pip install chai_lab==0.6.1")


def fold(entries, out, seed=0, extra=()):
    """Fold every entry, writing <out>/<name>/<name>_model.cif. Returns the names that failed."""
    binary = executable()
    fasta_dir = out / "fasta"
    fasta_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for entry in entries:
        name = entry["name"]
        target = out / name
        # Match rf3's skip_existing=True: a re-run must not redo finished folds, and must not silently
        # reuse an RF3 prediction either -- this tree is separate from predictions_<context>/ by name.
        if (target / f"{name}_model.cif").is_file():
            print(f"  {name}: already folded, skipping", flush=True)
            continue
        fasta = fasta_dir / f"{name}.fasta"
        fasta.write_text(to_fasta(entry))
        target.mkdir(parents=True, exist_ok=True)
        command = [binary, "fold", str(fasta), str(target), "--seed", str(seed), *extra]
        print(" ".join(command), flush=True)
        if subprocess.run(command, check=False).returncode:
            failed.append(name)
            continue
        # Chai names its output pred.model_idx_N.cif / .rank_N.cif depending on version; normalise to the
        # one path compare_predictions.py globs for, keeping the original alongside.
        produced = sorted(target.glob("*.cif")) + sorted(target.glob("*.pdb"))
        produced = [p for p in produced if p.name != f"{name}_model.cif"]
        if produced:
            shutil.copy(produced[0], target / f"{name}_model.cif")
        else:
            print(f"  {name}: chai produced no structure", file=sys.stderr)
            failed.append(name)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", required=True, help="an rf3_inputs_*.json written by validate_designs.py")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true", help="write the FASTAs and stop")
    args, extra = parser.parse_known_args()

    entries = json.loads(Path(args.inputs).read_text())
    out = Path(args.out)
    if args.prepare_only:
        fasta_dir = out / "fasta"
        fasta_dir.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            (fasta_dir / f"{entry['name']}.fasta").write_text(to_fasta(entry))
        print(f"{len(entries)} FASTAs -> {fasta_dir}")
        print(to_fasta(entries[0]).rstrip()[:400])
        return 0
    failed = fold(entries, out, args.seed, extra)
    print(f"\n{len(entries) - len(failed)}/{len(entries)} folded -> {out}")
    if failed:
        print(f"FAILED: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
