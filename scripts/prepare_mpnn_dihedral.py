"""Prepare LigandMPNN inputs for qualifying D-symmetric (two-ring) RFD3 designs.

`fes-wire prepare-mpnn-rings` assumes a single C-symmetric ring, so D4 assemblies need this path.
All 2n subunits are identical under Dn symmetry, so every equivalent position is tied across all chains
and one sequence is produced for the whole assembly. The coordinating Cys are held fixed.

usage (repo root, pinned env):
  python scripts/analyze_dihedral_runs.py RUN_ID            # writes the metrics this reads
  python scripts/prepare_mpnn_dihedral.py --run-id RUN_ID [--top 10]
  python scripts/cluster/run_ligandmpnn.py --run-id RUN_ID --stage ligandmpnn_dihedral_inputs --context assembly

Selection: usable, Fe-S network connected, at least --min-contacts cross-ring backbone contacts and at
least --min-distance A between the rings; ranked by cross-ring contacts.
"""
import argparse
import csv
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fes_wire import ligandmpnn_inputs  # noqa: E402
from fes_wire.rfd3 import contig_positions  # noqa: E402
from fes_wire.state import dump  # noqa: E402
from fes_wire.structures import protein, read, write  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--metrics", default="docs/analysis/d4_design_metrics.csv")
    parser.add_argument("--min-contacts", type=float, default=10,
                        help="minimum cross-ring backbone contacts (a real interface)")
    parser.add_argument("--min-distance", type=float, default=2.5,
                        help="minimum closest approach between the rings, in Angstrom")
    args = parser.parse_args()

    rows = [r for r in csv.DictReader(open(args.metrics)) if r["run"] == args.run_id]
    if not rows:
        sys.exit(f"No rows for {args.run_id} in {args.metrics}. Run scripts/analyze_dihedral_runs.py first")
    def qualifies(row):
        return (
            row["usable_and_connected"] == "1"
            and float(row["backbone_contacts_between_rings"]) >= args.min_contacts
            and float(row["min_atom_distance_between_rings_A"]) >= args.min_distance
        )

    selected = sorted(
        (r for r in rows if qualifies(r)),
        key=lambda r: -float(r["backbone_contacts_between_rings"]),
    )[: args.top]
    if not selected:
        sys.exit(
            f"No qualifying designs in {args.run_id} ({len(rows)} examined; needed >={args.min_contacts} "
            f"cross-ring contacts and >={args.min_distance} A separation)"
        )

    out = Path("runs", args.run_id, "ligandmpnn_dihedral_inputs")
    out.mkdir(parents=True, exist_ok=True)
    exports = []
    for row in selected:
        job = row["design"]
        cif = sorted(glob.glob(f"runs/{args.run_id}/rfd_outputs/{job}/*_model_*.cif.gz"))[0]
        metadata = json.loads(Path(cif[:-7] + ".json").read_text())
        sampled = metadata["specification"]["extra"]["sampled_contig"]
        positions = sorted(contig_positions(sampled).values())
        structure = read(cif)
        chains = [c.id for c in structure[0] if protein(c)]
        # Dn: every subunit is the same entity, so tie all of them and fix the same positions in each.
        mapping = {c: dict(layer=0, subunit=c) for c in chains}
        fixed = {c: positions for c in chains}
        folder = out / job
        write(structure, folder / "assembly.cif")
        path = ligandmpnn_inputs.export(structure, mapping, fixed, folder / "assembly")
        exports.append(dict(
            design=job, assembly=path, chains=len(chains),
            cross_ring_contacts=float(row["backbone_contacts_between_rings"]),
            min_distance_between_rings_A=float(row["min_atom_distance_between_rings_A"]),
            cross_ring_cluster_edge_A=float(row["min_cluster_edge_between_rings_A"]),
        ))
        print(f"  {job}: {len(chains)} chains, {len(positions)} fixed positions/chain, "
              f"{row['backbone_contacts_between_rings']} cross-ring contacts")
    dump(out / "candidates.json", exports)
    dump(Path("runs", args.run_id, "ligandmpnn_dihedral_inputs.json"), dict(directory=str(out)))
    print(f"{len(exports)} designs -> {out}")


if __name__ == "__main__":
    main()
