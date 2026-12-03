"""Compare RF3 predictions of designed sequences against the designed rings.

usage: python scripts/compare_predictions.py --run-id et1_r10_o      (repo root, pinned env)

Writes docs/analysis/<run>_validation.csv and prints a table. For each prediction it reports:
  plddt/ptm/iptm   RF3's own confidence summary (0-1). plddt is local per-residue confidence; ptm is
                   fold confidence; iptm is confidence in the chain-chain arrangement, so it is the one
                   that speaks to the ring assembly. Low iptm means RF3 does not believe the oligomer.
  ring_rmsd_A      CA RMSD of the whole ring, predicted onto designed, after rigid superposition
  chain_rmsd_A     best per-chain CA RMSD (fold accuracy of one subunit, ignoring ring assembly)
  cys_fe_A         largest "nearest Fe" distance over the coordinating Cys SG atoms in the prediction
                   (about 2.3 A in the experimental motif; large means the cluster site did not form)
  cluster_edge_A   largest edge-to-edge distance between neighbouring Fe2S2 clusters in the prediction
  network_ok       every neighbouring cluster pair within network_edge_A (default 14 A)
A design passes when the sequence folds back to the ring AND keeps the cluster network.
"""
import argparse
import csv
import glob
import gzip
import json
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser

CYS_FE_MAX = 3.0


def load(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        return MMCIFParser(QUIET=True).get_structure("s", handle)[0]


def protein_chains(model):
    return [c for c in model if any(r.id[0] == " " and "CA" in r for r in c)]


def ca_coords(chain):
    return np.array([r["CA"].coord for r in chain if r.id[0] == " " and "CA" in r])


def kabsch(p, q):
    pc, qc = p - p.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    rot = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(((pc @ rot - qc) ** 2).sum(1).mean()))


def superpose(p, q):
    """p moved onto q by optimal rigid transform, and the resulting RMSD."""
    pm, qm = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p - pm).T @ (q - qm))
    rot = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    moved = (p - pm) @ rot + qm
    return moved, float(np.sqrt(((moved - q) ** 2).sum(1).mean()))


def assembly_rmsd(pred_chains, ref_chains):
    """Assembly CA RMSD with chain identities resolved.

    Chain labels are NOT comparable between a prediction and a symmetric homo-oligomer: the predictor may
    build the same architecture with any labelling or ring register, and a naive concatenated RMSD then
    measures the labelling, not the structure. On d4i job_00049 the naive value sat at 22-27 A for every
    prediction including two that reproduced the designed D4 to within 0.5 A of radius. Chains are matched
    optimally (Hungarian assignment on per-chain RMSD) and the superposition re-fitted.
    """
    lengths = {len(c) for c in pred_chains} | {len(c) for c in ref_chains}
    n = min(lengths)
    pred = [c[:n] for c in pred_chains]
    ref = [c[:n] for c in ref_chains]
    if len(pred) != len(ref):
        return None
    flat_pred, flat_ref = np.vstack(pred), np.vstack(ref)
    moved, rmsd = superpose(flat_pred, flat_ref)
    for _ in range(3):  # matching and superposition are interdependent; a few passes converge
        blocks = [moved[i * n:(i + 1) * n] for i in range(len(pred))]
        cost = np.array([[np.sqrt(((a - b) ** 2).sum(1).mean()) for b in ref] for a in blocks])
        try:
            from scipy.optimize import linear_sum_assignment
            rows, cols = linear_sum_assignment(cost)
        except ImportError:  # greedy fallback
            rows, cols, taken = [], [], set()
            for i in range(len(blocks)):
                j = min((c for c in range(len(ref)) if c not in taken), key=lambda c: cost[i][c])
                taken.add(j); rows.append(i); cols.append(j)
        ordered_ref = np.vstack([ref[j] for j in cols])
        ordered_pred = np.vstack([blocks[i] for i in rows])
        moved, rmsd = superpose(ordered_pred, ordered_ref)
    return rmsd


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


def symmetry(chain_coords, rings=None):
    """(layer gap, radial sd, worst angular error) of chain centroids about the stack axis.

    The stack axis is the SMALLEST-variance principal axis: these assemblies are wider than they are tall, so
    the largest-variance axis lies in the ring plane and makes an exact D4 look unlayered. radial sd is 0 for
    a true ring; `network_ok` has passed on assemblies with it above 3 A.

    angle_err_deg is the reason radial sd is not enough. On et1 the predictions of the two designs whose
    subunit folds had radial sd 0.15-0.86 A -- reported as near-perfect rings -- while actually being a
    DIMER OF DIMERS: centroid angles in opposite pairs (0/182 and 61/242 deg) with heights alternating +/-6 A
    instead of the designed 90/180/270/360 deg at height 0. Two dimers at one radius keep radial spread near
    zero by construction, so only the angular spacing exposes them.

    `rings` is how many stacked rings the DESIGN has (1 for C4, 2 for D4). Pass the reference's value when
    scoring a prediction; left None it is inferred from this structure's own layering, which is only correct
    for the reference itself.
    """
    centroids = np.array([c.mean(0) for c in chain_coords])
    if len(centroids) < 4:
        return None, None, None
    x = centroids - centroids.mean(0)
    axis = np.linalg.svd(x)[2][-1]
    projection = x @ axis
    order = np.sort(projection)
    half = len(order) // 2
    gap = float(order[half:].min() - order[:half].max())
    in_plane = x - np.outer(projection, axis)
    radial = np.linalg.norm(in_plane, axis=1)
    if rings is None:
        rings = 1 if gap < 1.0 else 2
    return gap, float(radial.std()), angular_error(in_plane, projection, rings)


def clusters(model):
    return [r for r in model.get_residues() if r.get_resname() == "FES"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--context", default="ring")
    parser.add_argument("--tag", default="", help="output name used by validate_designs.py --tag")
    parser.add_argument("--network-edge", type=float, default=14.0)
    args = parser.parse_args()

    run = Path("runs", args.run_id)
    tag = args.tag or args.context
    index = json.loads((run / "validation" / f"rf3_index_{tag}.json").read_text())
    # C-symmetric runs go through `process-rfd`, which normalises each design and records it in
    # designs.json. D-symmetric runs never do (process-rfd expects C<order>), so fall back to the raw
    # RFD3 output for the design's job directory.
    designs = {}
    pointer = run / "processed.json"
    if pointer.is_file():
        folder = Path(json.loads(pointer.read_text())["directory"])
        designs = {r["design"]: r["structure"] for r in json.loads((folder / "designs.json").read_text())}

    def reference_path(design):
        if design in designs:
            return designs[design]
        found = sorted(glob.glob(str(run / "rfd_outputs" / design / "*_model_*.cif.gz")))
        if not found:
            raise FileNotFoundError(f"No reference structure for {design}")
        return found[0]

    predictions = run / "validation" / f"predictions_{tag}"
    rows = []
    for item in index:
        found = sorted(
            p for p in glob.glob(str(predictions / "**" / "*.cif*"), recursive=True)
            if Path(p).name.startswith(item["name"]) and ".json" not in p
        )
        if not found:
            rows.append(dict(item, status="no prediction"))
            continue
        summary = {}
        for path in glob.glob(str(Path(found[0]).parent / "*_summary_confidences.json")):
            summary = json.loads(Path(path).read_text())
            break
        predicted = load(found[0])
        reference = load(reference_path(item["design"]))
        pred_chains, ref_chains = protein_chains(predicted), protein_chains(reference)
        plddt = summary.get("overall_plddt", float(np.mean([a.bfactor for a in predicted.get_atoms()])))
        pred_ca = [ca_coords(c) for c in pred_chains]
        ref_ca = [ca_coords(c) for c in ref_chains]
        ring_rmsd = assembly_rmsd(pred_ca, ref_ca) if pred_ca and ref_ca else None
        # Score the prediction against the DESIGN's architecture: take the ring count from the reference,
        # so a collapsed 4-ring is not re-read as two tidy 2-rings and passed.
        ref_gap, ref_radial_sd, ref_angle_err = symmetry(ref_ca)
        ref_rings = 1 if (ref_gap is not None and ref_gap < 1.0) else 2
        layer_gap, radial_sd, angle_err = symmetry(pred_ca, rings=ref_rings)
        chain_rmsd = None
        if pred_chains and ref_chains:
            a, b = ca_coords(pred_chains[0]), ca_coords(ref_chains[0])
            if a.shape == b.shape:
                chain_rmsd = min(
                    kabsch(ca_coords(c), b) for c in pred_chains if ca_coords(c).shape == b.shape
                )
        fes = clusters(predicted)
        cys_fe = None
        iron = [a for r in fes for a in r if a.element.upper() == "FE"]
        sulfurs = [a for c in pred_chains for r in c if r.get_resname() == "CYS" and "SG" in r for a in [r["SG"]]]
        if iron and sulfurs:
            # for each Cys that is close enough to coordinate, how far is its nearest Fe
            per_cys = sorted(min(np.linalg.norm(s.coord - f.coord) for f in iron) for s in sulfurs)
            coordinating = [d for d in per_cys if d < 6.0]
            cys_fe = float(max(coordinating)) if coordinating else float(per_cys[0])
        edge = None
        if len(fes) > 1:
            centres = [np.array([a.coord for a in r]) for r in fes]
            pairs = sorted(
                float(np.linalg.norm(centres[i][:, None] - centres[j][None], axis=-1).min())
                for i in range(len(centres)) for j in range(i + 1, len(centres))
            )
            edge = pairs[len(fes) - 1] if len(pairs) >= len(fes) else pairs[-1]  # ring has n neighbour pairs
        rows.append(dict(
            item, status="ok", n_chains=len(pred_chains), n_clusters=len(fes),
            plddt=round(float(plddt), 3),
            ptm=None if "ptm" not in summary else round(summary["ptm"], 3),
            iptm=None if "iptm" not in summary else round(summary["iptm"], 3),
            ring_rmsd_A=None if ring_rmsd is None else round(ring_rmsd, 2),
            layer_gap_A=None if layer_gap is None else round(layer_gap, 1),
            radial_sd_A=None if radial_sd is None else round(radial_sd, 2),
            angle_err_deg=None if angle_err is None else round(angle_err, 1),
            ref_angle_err_deg=None if ref_angle_err is None else round(ref_angle_err, 1),
            ref_layer_gap_A=None if ref_gap is None else round(ref_gap, 1),
            ref_radial_sd_A=None if ref_radial_sd is None else round(ref_radial_sd, 2),
            chain_rmsd_A=None if chain_rmsd is None else round(chain_rmsd, 2),
            cys_fe_A=None if cys_fe is None else round(cys_fe, 2),
            cluster_edge_A=None if edge is None else round(edge, 1),
            network_ok=None if edge is None else bool(edge <= args.network_edge),
            cys_site_ok=None if cys_fe is None else bool(cys_fe <= CYS_FE_MAX),
        ))

    out = Path("docs/analysis")
    out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    # The filename must carry the context: a bonded run and an unbonded one are different experiments
    # on the same run id, and without this the second to finish silently overwrites the first.
    suffix = "" if tag in ("", "ring") else f"_{tag}"
    csv_path = out / f"{args.run_id}{suffix}_validation.csv"
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'design':>20} {'seq':>4} {'plddt':>6} {'iptm':>5} {'asmRMSD':>8} "
          f"{'chainRMSD':>10} {'gap':>6} {'radSD':>6} {'cys-Fe':>7} {'edge':>6} {'site':>5}")
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['design'][-20:]:>20} {r['rank']:>4}   ---  {r['status']}")
            continue
        fmt = lambda v, w=9, p=2: f"{v:>{w}.{p}f}" if isinstance(v, float) else f"{'n/a':>{w}}"
        print(f"{r['design'][-20:]:>20} {r['rank']:>4} {r['plddt']:>6.2f} "
              f"{fmt(r.get('iptm'), 5)} {fmt(r['ring_rmsd_A'], 8)} {fmt(r['chain_rmsd_A'], 10)} "
              f"{fmt(r.get('layer_gap_A'), 6, 1)} {fmt(r.get('radial_sd_A'), 6)} {fmt(r['cys_fe_A'], 7)} "
              f"{fmt(r['cluster_edge_A'], 6, 1)} {str(r['cys_site_ok']):>5}")
    targets = {(r.get("ref_layer_gap_A"), r.get("ref_radial_sd_A")) for r in rows if r["status"] == "ok"}
    for gap, sd in sorted(t for t in targets if t[0] is not None):
        print(f"{'designed target':>26} {gap:>36.1f} {sd:>6.2f}")
    print(f"\nwrote {csv_path}")


if __name__ == "__main__":
    main()
