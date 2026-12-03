"""Positive control: can RF3 predict a KNOWN D4 homo-octamer under the conditions we fold designs under?

Every designed assembly folds to iptm 0.31-0.38, independent of sequence quality (10 sequences of d4i
job_00049 vary 8x in chain RMSD and 0.06 in iptm). That number is only evidence against the *design* if the
predictor can score a real D4 octamer higher under the same call: no MSA, no template, sequence plus
composition only. Eight screening metrics in this project have reported something that was not there; this
checks the instrument before more GPU time is spent on the hypothesis.

The controls are experimentally determined D4 homo-8-mers with subunits bracketing the 60-residue design,
each verified at the ASSEMBLY level (an entry-level symmetry search is not reliable: 2NR5, 4M1X and 4HDD are
returned by a D4 entry query but their first assemblies are C1, C4 and C2).

Round 7 added the C4 set and the angular test. The et1 C4 designs fold at the subunit level (9/10 under
4.6 A, best 1.92 A) but 20 of 20 predictions build a DIMER OF DIMERS rather than a 4-fold ring. Whether that
is the design's fault or the predictor's is exactly the question this script exists to answer, and the D4
control answers it only for 8 chains -- 4 is half the chain-pairing problem and must be measured separately.

usage (repo root, pinned env):
    python scripts/control_native_oligomer.py --order 4              # C4 branch, RF3
    python scripts/control_native_oligomer.py --order 8              # D4 branch, RF3 (already done: 1 of 3)
    python scripts/control_native_oligomer.py --order 8 --engine chai
    ... --prepare-only   fetch natives and write the input, no folding
    ... --compare-only   score predictions already on disk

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
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser

sys.path.insert(0, str(Path(__file__).resolve().parent))

CHAINS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# (pdb id, subunit residues, resolution A). Entry-level symmetry search is not reliable, so every one of
# these was verified at the ASSEMBLY level and then checked geometrically: all have the chain count below and
# angular spacing within 1.0 deg of ideal with ~0 A height spread. The C4 set came from an RCSB assembly
# query (C4 / Global Symmetry / 4 instances / 1 protein entity / < 1.8 A / 70-140 residues, 75 hits) picked
# to bracket the 100-residue et1 subunit; measured ring radii 14.6-17.0 A against the design's 18.6-19.0 A.
CONTROLS = {
    4: [("1T1D", 100, 1.51), ("1QDV", 99, 1.60), ("1NC7", 110, 1.55)],
    8: [("1A92", 50, 1.80), ("2Z4P", 75, 1.95), ("7YDO", 83, 1.58)],
}
# Pre-registered pass criteria, set before any prediction was looked at.
CHAIN_RMSD_MAX = 3.0
ANGLE_ERR_MAX = 15.0


# Natives are shared by every control: the crystal structure does not depend on which engine is being
# qualified, and re-downloading per engine would both waste the cache and fail on an offline compute node.
# The legacy path is where the round-5 D4 octamers were cached before this script grew --order/--engine.
NATIVES = Path("runs", "control_natives")
LEGACY_NATIVES = [Path("runs", "control_native_d4", "natives")]


def cached(pdb_id):
    """An already-downloaded assembly, from the shared cache or any path an earlier version wrote to."""
    for directory in [NATIVES, *LEGACY_NATIVES]:
        candidate = directory / f"{pdb_id}.cif"
        if candidate.is_file() and candidate.stat().st_size:
            return candidate
    return None


def fetch(pdb_id):
    """First biological assembly as mmCIF. The asymmetric unit is not the octamer, so assembly 1 is required.

    Della's compute nodes have no outbound DNS, so a download here dies with socket.gaierror partway through
    a GPU allocation. Run `--prepare-only` on a login node first; this then finds the cached file and the
    GPU job never touches the network.
    """
    hit = cached(pdb_id)
    if hit is not None:
        return hit
    NATIVES.mkdir(parents=True, exist_ok=True)
    dest = NATIVES / f"{pdb_id}.cif"
    url = f"https://files.rcsb.org/download/{pdb_id.lower()}-assembly1.cif"
    request = urllib.request.Request(url, headers={"User-Agent": "structure-prediction-control/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            dest.write_bytes(response.read())
    except (urllib.error.URLError, OSError) as error:
        dest.unlink(missing_ok=True)
        sys.exit(
            f"Could not download {pdb_id} ({error}).\n\n"
            "Compute nodes on Della have no outbound network. Cache the natives on a LOGIN node first:\n"
            "    python scripts/control_native_oligomer.py --order 4 --prepare-only\n"
            "then submit the job, which will reuse "
            f"{NATIVES}/ and never open a socket."
        )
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


def angular_error(in_plane, heights, rings):
    """Worst deviation from ideal angular spacing, measured RING BY RING.

    Pooling every chain's angle and comparing to 360/n is wrong for a dihedral stack: the two rings of a
    real D4 octamer are STAGGERED, not eclipsed. 1A92's upper ring is rotated ~15 deg against its lower one
    and 2Z4P's ~24 deg, so the pooled spacings read 66-86 deg of "error" on three crystal structures that
    are each a perfect 90 deg C4 ring per layer. Split by height first, then test each layer.

    `rings` comes from the reference or the known symmetry, never from the structure being judged: a
    prediction that collapses a flat 4-ring into two stacked pairs would otherwise be scored as two
    well-formed 2-rings and pass.
    """
    if rings < 1 or len(in_plane) % rings:
        return None
    per_ring = len(in_plane) // rings
    if per_ring < 3:
        return None
    order = np.argsort(heights)
    worst = 0.0
    for layer in range(rings):
        index = order[layer * per_ring : (layer + 1) * per_ring]
        vectors = in_plane[index]
        reference = vectors[0] / np.linalg.norm(vectors[0])
        perpendicular = np.cross(np.cross(reference, vectors[1]), reference)
        perpendicular = perpendicular / np.linalg.norm(perpendicular)
        angles = np.sort(np.degrees(np.arctan2(vectors @ perpendicular, vectors @ reference)) % 360)
        spacing = np.diff(np.concatenate([angles, [angles[0] + 360]]))
        worst = max(worst, float(np.abs(spacing - 360.0 / per_ring).max()))
    return worst


def symmetry(model, rings=1):
    """(layer gap, radial sd, worst angular error) of the chain centroids about the stack axis.

    The stack axis is the SMALLEST-variance principal axis: a D4 assembly is wider than it is tall, so the
    largest-variance axis lies in the ring plane and makes a perfect octamer look unlayered.

    `rings` is the known symmetry of the control: 1 for C4, 2 for D4. It is never inferred from the
    structure, so a prediction that fails to stack is measured against what it was asked to build.
    """
    chains = protein_chains(model)
    centroids = np.array([ca_coords(c).mean(0) for c in chains])
    x = centroids - centroids.mean(0)
    axis = np.linalg.svd(x)[2][-1]
    projection = x @ axis
    order = np.sort(projection)
    half = len(order) // 2
    gap = float(order[half:].min() - order[:half].max())
    in_plane = x - np.outer(projection, axis)
    radial = np.linalg.norm(in_plane, axis=1)
    return gap, float(radial.std()), angular_error(in_plane, projection, rings)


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
    parser.add_argument("--order", type=int, default=8, choices=sorted(CONTROLS),
                        help="protein chains per assembly: 4 for the C4 ring branch, 8 for the D4 stack")
    parser.add_argument("--engine", default="rf3", choices=("rf3", "chai"),
                        help="which predictor to qualify; both are called MSA-free and template-free")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--designed-iptm", type=float, default=0.345,
                        help="median iptm of the designed assemblies, for the verdict line")
    args = parser.parse_args()

    symbol = "C4" if args.order == 4 else "D4"
    rings = 1 if args.order == 4 else 2
    RUN = Path("runs", f"control_native_{symbol.lower()}_{args.engine}")
    RUN.mkdir(parents=True, exist_ok=True)
    parser_cif = MMCIFParser(QUIET=True)

    entries, index = [], []
    for pdb_id, length, resolution in CONTROLS[args.order]:
        path = fetch(pdb_id)
        model = parser_cif.get_structure(pdb_id, str(path))[0]
        chains = protein_chains(model)
        sequence = sequence_of(model)
        gap, radial_sd, angle_err = symmetry(model, rings)
        if len(chains) != args.order:
            print(f"  skipping {pdb_id}: assembly 1 has {len(chains)} protein chains, not {args.order}",
                  file=sys.stderr)
            continue
        # A control that is not actually the symmetry it is supposed to represent would silently set the bar
        # in the wrong place, so measure the crystal structure too and refuse it if it fails its own test.
        if angle_err is None or angle_err > ANGLE_ERR_MAX:
            print(f"  skipping {pdb_id}: native angular error {angle_err} deg is not {symbol}",
                  file=sys.stderr)
            continue
        entries.append({"name": f"{pdb_id}_native",
                        "components": [{"seq": sequence, "chain_id": list(CHAINS[: args.order])}]})
        index.append(dict(pdb=pdb_id, expected_length=length, observed_length=len(sequence),
                          resolution=resolution, native_layer_gap_A=round(gap, 1),
                          native_radial_sd_A=round(radial_sd, 2),
                          native_angle_err_deg=round(angle_err, 1)))
        print(f"{pdb_id}: {len(chains)} chains, {len(sequence)} modelled residues "
              f"(SEQRES {length}), native layer gap {gap:.1f} A, radial sd {radial_sd:.2f} A, "
              f"angular error {angle_err:.1f} deg")

    if not entries:
        sys.exit("No usable controls")

    inputs_path = RUN / "rf3_inputs_control.json"
    inputs_path.write_text(json.dumps(entries, indent=1))
    (RUN / "rf3_index_control.json").write_text(json.dumps(index, indent=1))
    predictions = RUN / "predictions_control"
    # Round 5's D4 predictions predate the per-engine run directories. Score them where they are rather
    # than make the user re-run 3 octamer folds to apply a corrected metric.
    legacy = Path("runs", "control_native_d4", "predictions_control")
    if args.engine == "rf3" and not predictions.is_dir() and legacy.is_dir():
        print(f"using existing predictions at {legacy}")
        predictions = legacy
    print(f"\n{len(entries)} native {symbol} {args.order}-mers -> {inputs_path}")

    if not args.compare_only:
        if args.prepare_only:
            return
        if args.engine == "chai":
            # Same inputs, same qualification: whatever judges a design must first be shown to recover a
            # crystal structure of the same symmetry under the same MSA-free, template-free conditions.
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import chai_engine
            if chai_engine.fold(entries, predictions):
                sys.exit(1)
        else:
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
        native = parser_cif.get_structure("n", str(cached(pdb_id)))[0]
        summary = {}
        summary_file = folder / f"{pdb_id}_native_summary_confidences.json"
        if summary_file.is_file():
            summary = json.loads(summary_file.read_text())
        chain_rmsd, whole_rmsd = paired_rmsd(predicted, native)
        gap, radial_sd, angle_err = symmetry(predicted, rings)
        rows.append(dict(pdb=pdb_id, residues=record["observed_length"],
                         ptm=summary.get("ptm"), iptm=summary.get("iptm"),
                         chain_rmsd_A=round(chain_rmsd, 2), assembly_rmsd_A=round(whole_rmsd, 2),
                         layer_gap_A=round(gap, 1), radial_sd_A=round(radial_sd, 2),
                         angle_err_deg=None if angle_err is None else round(angle_err, 1),
                         native_layer_gap_A=record["native_layer_gap_A"],
                         native_radial_sd_A=record["native_radial_sd_A"],
                         native_angle_err_deg=record["native_angle_err_deg"],
                         passes=bool(chain_rmsd < CHAIN_RMSD_MAX
                                     and angle_err is not None and angle_err < ANGLE_ERR_MAX)))

    if not rows:
        sys.exit("No predictions to compare yet")

    header = (f"{'pdb':8}{'res':>5}{'ptm':>7}{'iptm':>7}{'chainRMSD':>11}{'asmRMSD':>9}"
              f"{'angErr':>8}{'gap':>7}{'radSD':>7}{'pass':>6}   native angErr/gap/radSD")
    print("\n" + header)
    for r in rows:
        iptm = "n/a" if r["iptm"] is None else f"{r['iptm']:.2f}"
        ptm = "n/a" if r["ptm"] is None else f"{r['ptm']:.2f}"
        ang = "n/a" if r["angle_err_deg"] is None else f"{r['angle_err_deg']:.1f}"
        print(f"{r['pdb']:8}{r['residues']:>5}{ptm:>7}{iptm:>7}{r['chain_rmsd_A']:>11.2f}"
              f"{r['assembly_rmsd_A']:>9.2f}{ang:>8}{r['layer_gap_A']:>7.1f}{r['radial_sd_A']:>7.2f}"
              f"{('YES' if r['passes'] else 'no'):>6}"
              f"   {r['native_angle_err_deg']:.1f} / {r['native_layer_gap_A']:.1f}"
              f" / {r['native_radial_sd_A']:.2f}")

    out = Path("docs/analysis")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"control_native_{symbol.lower()}_{args.engine}.json").write_text(json.dumps(rows, indent=1))

    # The structural criteria decide it, not iptm: round 5 showed iptm sits at 0.31-0.38 whether a
    # prediction reproduces the designed architecture or not, so it has no discriminating power here.
    passed = [r for r in rows if r["passes"]]
    print(f"\nPre-registered: qualifies if >= 2 of 3 natives come back at chain RMSD < {CHAIN_RMSD_MAX} A "
          f"AND angular error < {ANGLE_ERR_MAX} deg.")
    print(f"Result: {len(passed)} of {len(rows)} passed"
          + (f" ({', '.join(r['pdb'] for r in passed)})" if passed else ""))
    label = f"{args.engine} on native {symbol} {args.order}-mers"
    if len(passed) >= 2:
        print(f"\nVERDICT: QUALIFIED. {label} recovers crystal assemblies of this symmetry, so its verdict\n"
              f"         on a designed {symbol} assembly is evidence about the design. Re-score the designs\n"
              f"         with this engine and treat the assembly metrics as informative.")
    else:
        print(f"\nVERDICT: NOT QUALIFIED. {label} cannot recover crystal assemblies of this symmetry under\n"
              f"         MSA-free, template-free conditions. Any {symbol} assembly number it produces for a\n"
              f"         design is then a fact about the predictor, NOT evidence about the design. Judge\n"
              f"         designs on subunit fold and cluster geometry, which are control-calibrated.")
    scored = [r["iptm"] for r in rows if r["iptm"] is not None]
    if scored:
        print(f"\nFor reference, native iptm: {', '.join(f'{v:.2f}' for v in sorted(scored))}  "
              f"(designed assemblies: {args.designed_iptm:.2f}). Equal values mean iptm cannot gate "
              f"this branch in either direction.")
    print(f"\nwrote {out / f'control_native_{symbol.lower()}_{args.engine}.json'}")


if __name__ == "__main__":
    main()
