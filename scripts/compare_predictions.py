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
        pred_ring = np.concatenate([ca_coords(c) for c in pred_chains])
        ref_ring = np.concatenate([ca_coords(c) for c in ref_chains])
        ring_rmsd = kabsch(pred_ring, ref_ring) if pred_ring.shape == ref_ring.shape else None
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
            chain_rmsd_A=None if chain_rmsd is None else round(chain_rmsd, 2),
            cys_fe_A=None if cys_fe is None else round(cys_fe, 2),
            cluster_edge_A=None if edge is None else round(edge, 1),
            network_ok=None if edge is None else bool(edge <= args.network_edge),
            cys_site_ok=None if cys_fe is None else bool(cys_fe <= CYS_FE_MAX),
        ))

    out = Path("docs/analysis")
    out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / f"{args.run_id}_validation.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'design':>20} {'seq':>4} {'conf':>5} {'plddt':>6} {'ptm':>5} {'iptm':>5} {'ringRMSD':>9} "
          f"{'chainRMSD':>10} {'cys-Fe':>7} {'edge':>6} {'net':>4} {'site':>5}")
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['design'][-20:]:>20} {r['rank']:>4}   ---  {r['status']}")
            continue
        fmt = lambda v, w=9, p=2: f"{v:>{w}.{p}f}" if isinstance(v, float) else f"{'n/a':>{w}}"
        print(f"{r['design'][-20:]:>20} {r['rank']:>4} {r['confidence']:>5.2f} {r['plddt']:>6.2f} "
              f"{fmt(r.get('ptm'), 5)} {fmt(r.get('iptm'), 5)} {fmt(r['ring_rmsd_A'])} {fmt(r['chain_rmsd_A'], 10)} {fmt(r['cys_fe_A'], 7)} "
              f"{fmt(r['cluster_edge_A'], 6, 1)} {str(r['network_ok']):>4} {str(r['cys_site_ok']):>5}")
    print(f"\nwrote docs/analysis/{args.run_id}_validation.csv")


if __name__ == "__main__":
    main()
