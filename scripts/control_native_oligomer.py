"""Positive control: can RF3 predict a KNOWN D4 homo-octamer under the conditions we fold designs under?

Every designed assembly folds to iptm 0.31-0.38, independent of sequence quality (10 sequences of d4i
job_00049 vary 8x in chain RMSD and 0.06 in iptm). That number is only evidence against the *design* if the
predictor can score a real D4 octamer higher under the same call: no MSA, no template, sequence plus
composition only. Eight screening metrics in this project have reported something that was not there; this
checks the instrument before more GPU time is spent on the hypothesis.

The controls are experimentally determined D4 homo-8-mers with subunits bracketing the 60-residue design,
each verified at the ASSEMBLY level (an entry-level symmetry search is not reliable: 2NR5, 4M1X and 4HDD are
returned by a D4 entry query but their first assemblies are C1, C4 and C2).

usage (repo root, pinned env):
    python scripts/control_native_oligomer.py --prepare-only      # fetch natives, write the RF3 input
    python scripts/control_native_oligomer.py                     # ... and fold (GPU: ~5 min each)
    python scripts/control_native_oligomer.py --compare-only      # score predictions against the natives

Reads/writes runs/control_native_d4/. The comparison is against the experimental structure, so unlike
compare_predictions.py these numbers have a ground truth: if RF3 cannot recover a crystal octamer it has no
standing to judge a designed one.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser

sys.path.insert(0, str(Path(__file__).resolve().parent))

CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
RUN = Path("runs", "control_native_d4")
# (pdb id, subunit residues, resolution A) -- all three confirmed "D4 / Global Symmetry / Homo 8-mer"
CONTROLS = [("1A92", 50, 1.8), ("2Z4P", 75, 1.95), ("7YDO", 83, 1.58)]


def fetch(pdb_id, dest):
    """First biological assembly as mmCIF. The asymmetric unit is not the octamer, so assembly 1 is required."""
    if dest.is_file() and dest.stat().st_size:
        return dest
    url = f"https://files.rcsb.org/download/{pdb_id.lower()}-assembly1.cif"
    request = urllib.request.Request(url, headers={"User-Agent": "structure-prediction-control/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        dest.write_bytes(response.read())
    return dest


def sequence_of(model):
    """One-letter sequence of the first protein chain, from the residues that actually have coordinates."""
    three = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
             "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
             "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O"}
    chain = protein_chains(model)[0]
    return "".join(three.get(r.get_resname(), "X") for r in chain if r.id[0] == " " and "CA" in r)


def protein_chains(model):
    return [c for c in model if any(r.id[0] == " " and "CA" in r for r in c)]


def ca_coords(chain):
    return np.array([r["CA"].coord for r in chain if r.id[0] == " " and "CA" in r])


def kabsch(p, q):
    """RMSD after optimal superposition (same convention as compare_predictions.py)."""
    pc, qc = p - p.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    rot = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(((pc @ rot - qc) ** 2).sum(1).mean()))


def symmetry(model):
    """(layer gap, radial sd) of the chain centroids about the stack axis.

    The stack axis is the SMALLEST-variance principal axis: a D4 assembly is wider than it is tall, so the
    largest-variance axis lies in the ring plane and makes a perfect octamer look unlayered.
    """
    chains = protein_chains(model)
    centroids = np.array([ca_coords(c).mean(0) for c in chains])
    x = centroids - centroids.mean(0)
    axis = np.linalg.svd(x)[2][-1]
    projection = x @ axis
    order = np.sort(projection)
    half = len(order) // 2
    gap = float(order[half:].min() - order[:half].max())
    radial = np.linalg.norm(x - np.outer(projection, axis), axis=1)
    return gap, float(radial.std())


def paired_rmsd(predicted, native):
    """(best per-chain RMSD, whole-assembly RMSD) between two models of the same oligomer.

    Chain order is not comparable between a prediction and a crystal assembly, so chains are matched greedily
    on their own CA coordinates and the assembly RMSD is taken over that matching.
    """
    p_chains = [ca_coords(c) for c in protein_chains(predicted)]
    n_chains = [ca_coords(c) for c in protein_chains(native)]
    length = min(min(len(c) for c in p_chains), min(len(c) for c in n_chains))
    p_chains = [c[:length] for c in p_chains]
    n_chains = [c[:length] for c in n_chains]
    per_chain = min(kabsch(p, n_chains[0]) for p in p_chains)

    used, pairs = set(), []
    for p in p_chains:
        best = min((kabsch(p, n), j) for j, n in enumerate(n_chains) if j not in used)
        used.add(best[1])
        pairs.append((p, n_chains[best[1]]))
    whole = kabsch(np.vstack([p for p, _ in pairs]), np.vstack([n for _, n in pairs]))
    return per_chain, whole


def checkpoint():
    env = os.environ.get("RF3_CHECKPOINT", "")
    if env and Path(env).is_file():
        return env
    dirs = [Path.home() / "foundry_checkpoints", Path.home() / ".foundry" / "checkpoints"]
    dirs += [a / "foundry_checkpoints" for a in Path.cwd().resolve().parents]
    found = sorted(p for d in dirs for p in d.glob("rf3*.ckpt"))
    if not found:
        sys.exit("No RF3 checkpoint found. Set RF3_CHECKPOINT or install with `foundry install rf3`")
    return str(found[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--designed-iptm", type=float, default=0.345,
                        help="median iptm of the designed assemblies, for the verdict line")
    args = parser.parse_args()

    natives = RUN / "natives"
    natives.mkdir(parents=True, exist_ok=True)
    parser_cif = MMCIFParser(QUIET=True)

    entries, index = [], []
    for pdb_id, length, resolution in CONTROLS:
        path = fetch(pdb_id, natives / f"{pdb_id}.cif")
        model = parser_cif.get_structure(pdb_id, str(path))[0]
        chains = protein_chains(model)
        sequence = sequence_of(model)
        gap, radial_sd = symmetry(model)
        if len(chains) != 8:
            print(f"  skipping {pdb_id}: assembly 1 has {len(chains)} protein chains, not 8", file=sys.stderr)
            continue
        entries.append({"name": f"{pdb_id}_native",
                        "components": [{"seq": sequence, "chain_id": list(CHAINS[:8])}]})
        index.append(dict(pdb=pdb_id, expected_length=length, observed_length=len(sequence),
                          resolution=resolution, native_layer_gap_A=round(gap, 1),
                          native_radial_sd_A=round(radial_sd, 2)))
        print(f"{pdb_id}: {len(chains)} chains, {len(sequence)} modelled residues "
              f"(SEQRES {length}), native layer gap {gap:.1f} A, radial sd {radial_sd:.2f} A")

    if not entries:
        sys.exit("No usable controls")

    inputs_path = RUN / "rf3_inputs_control.json"
    inputs_path.write_text(json.dumps(entries, indent=1))
    (RUN / "rf3_index_control.json").write_text(json.dumps(index, indent=1))
    predictions = RUN / "predictions_control"
    print(f"\n{len(entries)} native octamers -> {inputs_path}")

    if not args.compare_only:
        if args.prepare_only:
            return
        if not shutil.which("rf3"):
            sys.exit("`rf3` not on PATH. Activate the pinned RFD3 environment")
        command = ["rf3", "fold", f"inputs={inputs_path}", f"out_dir={predictions}",
                   f"ckpt_path={checkpoint()}", "skip_existing=True"]
        print(" ".join(command), flush=True)
        code = subprocess.run(command, check=False).returncode
        if code:
            sys.exit(code)

    rows = []
    for record in index:
        pdb_id = record["pdb"]
        folder = predictions / f"{pdb_id}_native"
        model_files = sorted(folder.glob(f"{pdb_id}_native_model.cif"))
        if not model_files:
            print(f"  no prediction for {pdb_id} yet", file=sys.stderr)
            continue
        predicted = parser_cif.get_structure("p", str(model_files[0]))[0]
        native = parser_cif.get_structure("n", str(natives / f"{pdb_id}.cif"))[0]
        summary = {}
        summary_file = folder / f"{pdb_id}_native_summary_confidences.json"
        if summary_file.is_file():
            summary = json.loads(summary_file.read_text())
        chain_rmsd, whole_rmsd = paired_rmsd(predicted, native)
        gap, radial_sd = symmetry(predicted)
        rows.append(dict(pdb=pdb_id, residues=record["observed_length"],
                         ptm=summary.get("ptm"), iptm=summary.get("iptm"),
                         chain_rmsd_A=round(chain_rmsd, 2), assembly_rmsd_A=round(whole_rmsd, 2),
                         layer_gap_A=round(gap, 1), radial_sd_A=round(radial_sd, 2),
                         native_layer_gap_A=record["native_layer_gap_A"],
                         native_radial_sd_A=record["native_radial_sd_A"]))

    if not rows:
        sys.exit("No predictions to compare yet")

    header = f"{'pdb':8}{'res':>5}{'ptm':>7}{'iptm':>7}{'chainRMSD':>11}{'asmRMSD':>9}{'gap':>7}{'radSD':>7}   vs native gap/radSD"
    print("\n" + header)
    for r in rows:
        iptm = "n/a" if r["iptm"] is None else f"{r['iptm']:.2f}"
        ptm = "n/a" if r["ptm"] is None else f"{r['ptm']:.2f}"
        print(f"{r['pdb']:8}{r['residues']:>5}{ptm:>7}{iptm:>7}{r['chain_rmsd_A']:>11.2f}"
              f"{r['assembly_rmsd_A']:>9.2f}{r['layer_gap_A']:>7.1f}{r['radial_sd_A']:>7.2f}"
              f"   {r['native_layer_gap_A']:.1f} / {r['native_radial_sd_A']:.2f}")

    out = Path("docs/analysis")
    out.mkdir(parents=True, exist_ok=True)
    (out / "control_native_d4.json").write_text(json.dumps(rows, indent=1))

    scored = [r["iptm"] for r in rows if r["iptm"] is not None]
    if scored:
        best = max(scored)
        print(f"\nnative iptm: {', '.join(f'{v:.2f}' for v in sorted(scored))}  "
              f"(designed assemblies: {args.designed_iptm:.2f})")
        if best < args.designed_iptm + 0.1:
            print("VERDICT: RF3 does not score real D4 octamers above the designs under these conditions.\n"
                  "         iptm ~0.34 on the designs is then a fact about unaided multi-chain prediction,\n"
                  "         NOT evidence against the designed assembly. Assembly conclusions are unfounded;\n"
                  "         judge designs on subunit fold and cluster geometry instead.")
        else:
            print("VERDICT: RF3 scores real D4 octamers well above the designs, so the instrument works and\n"
                  "         iptm ~0.34 is genuine evidence that the designed assembly does not form.")
    print(f"\nwrote {out / 'control_native_d4.json'}")


if __name__ == "__main__":
    main()
