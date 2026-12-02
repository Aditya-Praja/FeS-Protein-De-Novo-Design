"""Analyse D-symmetric (two stacked rings) RFD3 outputs: inter-ring geometry and Fe-S connectivity.

usage: python scripts/analyze_dihedral_runs.py RUN_ID [RUN_ID ...]   (repo root, Biopython + networkx needed)
Writes docs/analysis/d4_design_metrics.csv and d4_run_summary.md.

Per design: peptide breaks, motif found (CA), thickness of each ring, closest atoms between the rings,
backbone contacts across the rings, cluster-to-cluster edge distances within and between rings, and whether
all clusters form one connected network (edge-to-edge <= network_edge_A). Geometric proxies only.
"""
import csv
import glob
import json
import statistics as st
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fes_wire import cofactor_network  # noqa: E402
from fes_wire.structures import BACKBONE, cofactors, coords, protein, read  # noqa: E402

EDGE_CUTOFF = 14.0
# Clashes are counted, not thresholded on the single closest pair. On unrelaxed RFD3 backbones the
# closest approach is anti-correlated with interface size (Spearman -0.40, p=0.004 over d4i's 50
# designs): the largest interfaces carry a handful of merely tight backbone contacts, so a cutoff on
# the minimum rejects the best designs and keeps floor-level ones. Interpenetration shows up instead
# as many pairs below CLASH, which is what MAX_CLASH_PAIRS gates on.
CLASH = 2.2          # a heavy-atom pair this close is a real overlap, not a tight contact
MAX_CLASH_PAIRS = 0  # interpenetrated layers give tens of such pairs; clean interfaces give none
MIN_CROSS_CONTACTS = 10  # a connected cluster network means little if no protein bridges the rings
MAX_CROSS_CONTACTS = 1000  # far above this the two "rings" are interdigitated, not stacked layers
# Thickness above this and a "ring" is a subunit smeared along z rather than a layer, which inflates
# cross-ring contacts without making a stack. Scaled to the layer gap the run was built at.
MAX_THICKNESS_PER_GAP = 2.0


def analyze(structure, cfg):
    chains = [c for c in structure[0] if protein(c)]
    clusters = cofactors(structure)
    breaks = 0
    for c in chains:
        res = [r for r in protein(c) if "C" in r and "N" in r]
        breaks += sum(1 for a, b in zip(res, res[1:]) if np.linalg.norm(a["C"].coord - b["N"].coord) > 1.8)
    z_of = {c.id: np.mean([a.coord[2] for r in protein(c) for a in r if a.name == "CA"]) for c in chains}
    ring_of = {cid: 0 if z > 0 else 1 for cid, z in z_of.items()}
    members = {k: [c for c in chains if ring_of[c.id] == k] for k in (0, 1)}
    atoms = {k: np.array([a.coord for c in members[k] for a in c.get_atoms()]) for k in (0, 1)}
    bb = {k: np.array([a.coord for c in members[k] for r in protein(c) for a in r if a.name in BACKBONE]) for k in (0, 1)}
    thickness = {k: float(np.ptp(np.array([a.coord[2] for c in members[k] for r in protein(c) for a in r if a.name == "CA"]))) for k in (0, 1)}
    separation = cKDTree(atoms[0]).query(atoms[1])[0]
    min_between = float(separation.min())
    clash_pairs = int((separation < CLASH).sum())
    contacts_between = int(sum(len(x) for x in cKDTree(bb[0]).query_ball_tree(cKDTree(bb[1]), 5.0)))
    # cluster graph: layer = ring, subunit = azimuth index around the axis
    centers = [coords(c).mean(0) for c in clusters]
    order = cfg["order"]
    chain_map = {}
    for c, xyz in zip(clusters, centers):
        angle = (np.degrees(np.arctan2(xyz[1], xyz[0])) % 360) / (360 / order)
        chain_map[c.parent.id] = dict(layer=0 if xyz[2] > 0 else 1, subunit=str(int(round(angle)) % order))
    graph = cofactor_network.analyze(structure, chain_map, EDGE_CUTOFF)
    kinds = {"intra": [], "cross": []}
    for d in graph["distances"]:
        kinds["intra" if d["layer_separation"] == 0 else "cross"].append(d["minimum_heavy_atom_distance_A"])
    return dict(
        chains=len(chains),
        rings=sorted(len(v) for v in members.values()),
        breaks_per_chain=round(breaks / max(len(chains), 1), 2),
        thickness_ring0_A=round(thickness[0], 1),
        thickness_ring1_A=round(thickness[1], 1),
        min_atom_distance_between_rings_A=round(min_between, 2),
        clash_pairs_between_rings=clash_pairs,
        backbone_contacts_between_rings=contacts_between,
        min_cluster_edge_within_ring_A=round(min(kinds["intra"]), 1),
        min_cluster_edge_between_rings_A=round(min(kinds["cross"]), 1),
        network_components=len(graph["components"]),
        network_connected=len(graph["components"]) == 1,
    )


def motif_found(cif, reference_pdb, fixed_numbers, tol=2.0):
    """Fraction of chain-A fixed residues whose CA is found in the output (after removing a rigid shift)."""
    from Bio.PDB import PDBParser

    out = read(cif)
    xyz = np.array([r["CA"].coord for c in out[0] if protein(c) for r in protein(c) if "CA" in r])
    ref = PDBParser(QUIET=True).get_structure("r", reference_pdb)[0]
    wanted = np.array([r["CA"].coord for r in ref["A"] if r.id[1] in fixed_numbers and "CA" in r])
    offset = np.zeros(3)
    for _ in range(3):
        near = np.array([xyz[np.linalg.norm(xyz - (w - offset), axis=1).argmin()] for w in wanted])
        offset = (wanted - near).mean(0)
    d = np.array([np.linalg.norm(xyz - (w - offset), axis=1).min() for w in wanted])
    return float((d < tol).mean())


def main(runs):
    rows = []
    for run in runs:
        manifest = json.load(open(f"runs/{run}/manifest.json"))
        cfg, prepared = manifest["config"], Path(manifest["inputs"])
        spec = next(iter(json.load(open(prepared / "inputs.json")).values()))
        fixed = {int(k[1:].split("-")[0]) + i for k in spec["select_fixed_atoms"] if k[0] == "A" and k[1:2].isdigit()
                 for i in range((int(k[1:].split("-")[1]) - int(k[1:].split("-")[0])) + 1 if "-" in k else 1)}
        for cif in sorted(glob.glob(f"runs/{run}/rfd_outputs/job_*/*_model_*.cif.gz")):
            result = analyze(read(cif), cfg)
            result.update(
                run=run,
                design=Path(cif).parent.name,
                layer_gap_A=cfg.get("layer_gap_A"),
                radius_A=cfg["radius_A"],
                motif_found=round(motif_found(cif, prepared / "symmetric_motif.pdb", fixed), 2),
            )
            result["usable"] = int(
                result["chains"] == 2 * cfg["order"]
                and result["motif_found"] == 1.0
                and result["breaks_per_chain"] <= 1
                and result["clash_pairs_between_rings"] <= MAX_CLASH_PAIRS
            )
            # Two layers, not one subunit stretched across the gap.
            gap = result["layer_gap_A"]
            result["layers_distinct"] = int(
                gap is not None
                and max(result["thickness_ring0_A"], result["thickness_ring1_A"]) <= MAX_THICKNESS_PER_GAP * gap
            )
            # A real two-ring assembly also needs protein actually bridging the rings, and not so much
            # contact that the layers have merged into one body.
            result["real_interface"] = int(
                MIN_CROSS_CONTACTS <= result["backbone_contacts_between_rings"] <= MAX_CROSS_CONTACTS
            )
            result["usable_and_connected"] = int(result["usable"] and result["network_connected"])
            result["qualifying"] = int(
                result["usable_and_connected"] and result["real_interface"] and result["layers_distinct"]
            )
            rows.append(result)
    out = Path("docs/analysis")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "d4_design_metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run", "design"] + [k for k in rows[0] if k not in ("run", "design")])
        writer.writeheader()
        writer.writerows(rows)
    med = lambda rs, k: f"{st.median(r[k] for r in rs):g}"
    lines = [
        "| run | gap (Å) | radius (Å) | n | breaks / chain | min atom distance between rings (Å) | clash pairs | cross-ring cluster edge (Å) | cross-ring contacts | ring thickness (Å) | clashing | too thick | no interface | qualifying |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        rs = [r for r in rows if r["run"] == run]
        if rs:
            lines.append(
                f"| `{run}` | {rs[0]['layer_gap_A']:g} | {rs[0]['radius_A']:g} | {len(rs)} | {med(rs,'breaks_per_chain')} | "
                f"{med(rs,'min_atom_distance_between_rings_A')} | {med(rs,'clash_pairs_between_rings')} | "
                f"{med(rs,'min_cluster_edge_between_rings_A')} | "
                f"{med(rs,'backbone_contacts_between_rings')} | {med(rs,'thickness_ring0_A')} | "
                f"{sum(r['clash_pairs_between_rings'] > MAX_CLASH_PAIRS for r in rs)}/{len(rs)} | "
                f"{sum(not r['layers_distinct'] for r in rs)}/{len(rs)} | "
                f"{sum(not r['real_interface'] for r in rs)}/{len(rs)} | "
                f"**{sum(r['qualifying'] for r in rs)}/{len(rs)}** |"
            )
    (out / "d4_run_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
