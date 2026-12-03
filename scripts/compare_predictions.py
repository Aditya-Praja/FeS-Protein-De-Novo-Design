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


def symmetry(chain_coords):
    """(layer gap, radial sd, worst angular error) of chain centroids about the stack axis.

    The stack axis is the SMALLEST-variance principal axis: these assemblies are wider than they are tall, so
    the largest-variance axis lies in the ring plane and makes an exact D4 look unlayered. radial sd is 0 for
    a true ring; `network_ok` has passed on assemblies with it above 3 A.

    angle_err_deg is the reason radial sd is not enough. On et1 the five best predictions all had radial sd
    0.15-0.38 and a ring radius within 0.5-2.9 A of the design, yet they were a DIMER OF DIMERS, not a C4
    ring: chain angles came in opposite pairs (0/182 and 61/242 degrees) with heights alternating +/-6 A.
    Two dimers at one radius keep radial sd near zero, so only the angular spacing exposes it. For an
    n-fold ring the centroids must sit 360/n degrees apart; this returns the largest deviation from that.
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

    # Angular spacing in the ring plane. A D4 stack is two rings of n/2, so compare against the ring size,
    # not the chain count: both layers project onto the same set of angles.
    ring_n = len(centroids) if gap < 1.0 else len(centroids) // 2
    reference = in_plane[0] / np.linalg.norm(in_plane[0])
    perpendicular = np.cross(axis, reference)
    angles = np.sort(np.degrees(np.arctan2(in_plane @ perpendicular, in_plane @ reference)) % 360)
    spacing = np.diff(np.concatenate([angles, [angles[0] + 360]]))
    # For a stack, each angle is visited twice, so the gaps alternate ~0 and ~360/ring_n; keep the non-zero.
    spacing = spacing[spacing > 1.0] if ring_n < len(centroids) else spacing
    angle_err = float(np.abs(spacing - 360.0 / ring_n).max()) if len(spacing) else None
    return gap, float(radial.std()), angle_err


def clusters(model):
    return [r for r in model.get_residues() if r.get_resname() == "FES"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--context", default="ring")
    parser.add_argument("--network-edge", type=float, default=14.0)
    args = parser.parse_args()

    run = Path("runs", args.run_id)
    index = json.loads((run / "validation" / f"rf3_index_{args.context}.json").read_text())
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

    predictions = run / "validation" / f"predictions_{args.context}"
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
        layer_gap, radial_sd, angle_err = symmetry(pred_ca)
        ref_gap, ref_radial_sd, ref_angle_err = symmetry(ref_ca)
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
    suffix = "" if args.context in ("", "ring") else f"_{args.context}"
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
