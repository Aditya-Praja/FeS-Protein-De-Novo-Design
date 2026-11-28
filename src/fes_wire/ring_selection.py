"""Ring-level (single C-symmetric ring) selection, independent of any stacking.

A ring passes when it is clean in the ring evaluation, its neighbouring chains form a real interface,
RFD3 reports few clashes and (optionally) its Fe2S2 clusters form one connected electron-transfer network
within the ring (edge-to-edge distance <= network_edge_A). These are geometric proxies only.
"""
from . import cofactor_network
from .structures import read


def neighbour_contacts(ring_row, chains):
    """Backbone contacts between each chain and the next one around the ring."""
    by_pair = {frozenset(i["chains"]): i["contacts"] for i in ring_row["interfaces"]}
    return [by_pair[frozenset((chains[i], chains[(i + 1) % len(chains)]))] for i in range(len(chains))]


def rfd3_clashes(record):
    metrics = record.get("model_metadata", {}).get("metrics", {})
    parts = [
        metrics.get("n_clashing.interresidue_clashes_w_sidechain"),
        metrics.get("n_clashing.interresidue_clashes_w_backbone"),
    ]
    return None if any(p is None for p in parts) else int(sum(parts))


def evaluate(ring_row, record, cfg):
    chains = [m["chain"] for m in ring_row["monomers"]]
    contacts = neighbour_contacts(ring_row, chains)
    structure = read(record["structure"])
    graph = cofactor_network.analyze(
        structure, {c: dict(layer=0, subunit=c) for c in chains}, cfg["network_edge_A"]
    )
    edges = [
        d["minimum_heavy_atom_distance_A"] for d in graph["distances"] if d["kind"] == "intraring"
    ]
    clashes = rfd3_clashes(record)
    reasons = list(ring_row["reasons"])
    if min(contacts) < cfg["ring_min_neighbour_contacts"]:
        reasons.append(
            f"Weak ring interface: minimum neighbour contacts {min(contacts)} < {cfg['ring_min_neighbour_contacts']}"
        )
    if clashes is not None and clashes > cfg["ring_max_rfd3_clashes"]:
        reasons.append(f"RFD3 clashes {clashes} > {cfg['ring_max_rfd3_clashes']}")
    connected = len(graph["components"]) == 1
    if cfg["ring_require_network"] and not connected:
        reasons.append("Fe-S clusters not connected within the ring")
    score = (
        min(min(contacts), 100)
        + (20 if connected else 0)
        - 5 * (clashes or 0)
    )
    return dict(
        design=ring_row["design"],
        passed=not reasons,
        reasons=reasons,
        score=float(score),
        neighbour_contacts=contacts,
        min_neighbour_contacts=min(contacts),
        rfd3_clashes=clashes,
        ring_network_components=len(graph["components"]),
        ring_network_connected=connected,
        min_cluster_edge_A=min(edges) if edges else None,
        max_neighbour_cluster_edge_A=max(edges) if edges else None,
        ring_thickness_CA_A=ring_row["ring_thickness_CA_A"],
        ring_diameter_CA_A=ring_row["ring_diameter_CA_A"],
        symmetry_rmsd_A=ring_row["symmetry_rmsd_A"],
        motif_rmsd_A=record["motif_rmsd_A"],
        structure=record["structure"],
    )


def rank(rows):
    return sorted(rows, key=lambda r: (not r["passed"], -r["score"]))
