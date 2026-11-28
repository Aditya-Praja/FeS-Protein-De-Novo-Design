from pathlib import Path
import numpy as np
from .structures import (
    read,
    write,
    coords,
    protein,
    cofactors,
    residues_by_label,
    transformed,
    empty,
)
from .geometry import fit
from .state import load

REVISION = "a13b299a05897b951ea28b65e977eebb984380bc"
LIGANDMPNN_REVISION = "26ec57ac976ade5379920dbd43c7f97a91cf82de"


def _flank_fragments(selections, flank):
    """Expand each donor residue by +/- flank and merge into contiguous (chain, start, end) ranges."""
    spans = {}
    for label in selections:
        chain, number = label[0], int(label[1:])
        spans.setdefault(chain, []).append((number - flank, number + flank))
    fragments = []
    for chain, ranges in spans.items():
        start, end = sorted(ranges)[0]
        for a, b in sorted(ranges)[1:]:
            if a <= end + 1:
                end = max(end, b)
            else:
                fragments.append((chain, start, end))
                start, end = a, b
        fragments.append((chain, start, end))
    return fragments


def _indexed_contig(selections, flank, length):
    """RFD3 contig that fixes the donor fragments at native spacing (native gaps between fragments).

    Returns e.g. '3-54,A38-50,25,A76-80,3-54' for length 100: free lead/tail segments share the
    residues left over after the fixed fragments and the native gaps.
    """
    fragments = _flank_fragments(selections, flank)
    if len({c for c, _, _ in fragments}) != 1:
        raise ValueError("Indexed contig supports a single source chain")
    fragments = sorted(fragments, key=lambda f: f[1])
    chain = fragments[0][0]
    parts, fixed, gaps = [], 0, 0
    for i, (_, a, b) in enumerate(fragments):
        if i:
            gap = a - fragments[i - 1][2] - 1
            if gap < 1:
                raise ValueError("Fragments must be separated by at least one residue")
            parts.append(str(gap))
            gaps += gap
        parts.append(f"{chain}{a}-{b}" if b > a else f"{chain}{a}")
        fixed += b - a + 1
    free = length - fixed - gaps
    if free < 6:
        raise ValueError(f"length {length} leaves only {free} free residues for the motif contig")
    edge = f"3-{free - 3}"
    return ",".join([edge] + parts + [edge])


def specification(cfg, validation, input_path):
    selections = validation["atom_selections"]
    flank = int(cfg.get("flank", 0))
    indexed = bool(cfg.get("indexed", False))
    # Source labels refer to one ASU. Symmetric input includes all protein and FES copies.
    if flank > 0 or indexed:
        # Fix contiguous fragments (donor +/- flank). Donors keep their side-chain atoms fixed;
        # flanking residues fix the backbone only.
        fragments = _flank_fragments(selections, flank)
        motif = ",".join(f"{c}{a}-{b}" if b > a else f"{c}{a}" for c, a, b in fragments)
        fixed = {}
        for chain, start, end in fragments:
            run_start = start
            for number in range(start, end + 1):
                label = f"{chain}{number}"
                if label in selections:
                    if run_start < number:
                        fixed[f"{chain}{run_start}-{number - 1}" if number - 1 > run_start else f"{chain}{run_start}"] = "BKBN"
                    fixed[label] = selections[label]
                    run_start = number + 1
            if run_start <= end:
                fixed[f"{chain}{run_start}-{end}" if end > run_start else f"{chain}{run_start}"] = "BKBN"
        fixed["FES"] = "ALL"
    else:
        motif = ",".join(selections)
        fixed = dict(selections, FES="ALL")
    placement = (
        dict(contig=_indexed_contig(selections, flank, cfg["length"]))  # fixed sequence positions
        if indexed
        else dict(unindex=motif)  # RFD3 chooses where the fragments go
    )
    return {
        cfg["run_id"]: dict(
            input=Path(input_path).name,
            ligand="FES",
            **placement,
            length=cfg["length"],
            select_fixed_atoms=fixed,
            allow_ligand_on_existing_chain=True,
            **(
                dict(symmetry=dict(id=f"C{cfg['order']}", is_symmetric_motif=True))
                if cfg["order"] > 1
                else {}  # order 1 = monomer control without symmetry
            ),
        )
    }


def discover(folder):
    found = sorted(
        p
        for p in Path(folder).rglob("*")
        if p.is_file()
        and (p.suffix in (".pdb", ".cif") or p.name.endswith(".cif.gz"))
        and "_noisy_" not in p.name
        and "_denoised_" not in p.name
    )
    
    packed = {p.with_name(p.name.removesuffix(".gz")) for p in found if p.name.endswith(".cif.gz")}
    return [p for p in found if p not in packed]


def normalize(path, reference, validation, cfg, destination):
    stem = path.name.removesuffix(".gz").rsplit(".", 1)[0]
    sidecar = path.with_name(stem + ".json")
    metadata = load(sidecar)
    mapping = metadata.get("diffused_index_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Missing explicit RFD3 diffused_index_map")
    if metadata.get("metrics", {}).get("n_conjoined_residues", 0):
        raise ValueError("Ambiguous conjoined motif residues")
    spec = metadata.get("specification", {})
    if spec.get("symmetry", {}).get("id", "").upper() != f"C{cfg['order']}":
        raise ValueError("Output specification symmetry disagrees with run")
    structure = read(path)
    unknown = [
        r.resname
        for r in structure.get_residues()
        if r.id[0] != " " and r.resname not in ("FES", "HOH", "WAT")
    ]
    if unknown:
        raise ValueError(f"Unrecognized molecular components require explicit handling: {unknown}")
    lookup, ref_lookup = residues_by_label(structure), residues_by_label(reference)
    mapped, source_points, target_points = {}, [], []
    source_chains = list(reference[0])
    for chain in source_chains:
        targets = []
        for original, names in validation["atom_selections"].items():
            key = chain.id + original[1:]
            target = mapping.get(key)
            if not isinstance(target, str) or target not in lookup:
                raise ValueError(f"Missing or ambiguous explicit motif mapping {key}: {target}")
            residue, ref = lookup[target], ref_lookup[key]
            if residue.id[0] != " " or residue.resname != ref.resname:
                raise ValueError(f"Motif residue identity changed at {target}")
            for name in names.split(","):
                if name not in residue:
                    raise ValueError(f"Constrained atom missing {target}/{name}")
                source_points.append(ref[name].coord)
                target_points.append(residue[name].coord)
            targets.append(target)
            mapped[key] = target
        if len({lookup[t].parent.id for t in targets}) != 1:
            raise ValueError("One ASU motif maps across multiple protein chains")
    if len(set(mapped.values())) != len(mapped):
        raise ValueError("Many-to-one motif mapping")
    protein_chains = [c for c in structure[0] if protein(c)]
    if len(protein_chains) != cfg["order"]:
        raise ValueError("Incorrect number of protein subunits")
    target_chains = [
        lookup[mapped[c.id + next(iter(validation["atom_selections"]))[1:]]].parent.id
        for c in source_chains
    ]
    if len(set(target_chains)) != cfg["order"]:
        raise ValueError("ASU motifs fail to cover distinct chains")
    rotation, translation, rmsd = fit(coords_array(target_points), coords_array(source_points))
    if rmsd > cfg["max_motif_rmsd_A"]:
        raise ValueError(f"Constrained motif RMSD {rmsd:.3f} A exceeds limit")
    structure = transformed(structure, rotation, translation)
    normalized = empty()
    output_mapping, fixed = {}, {}
    for source_chain, target_chain in zip(source_chains, target_chains):
        old_chain = structure[0][target_chain]
        from Bio.PDB.Chain import Chain

        new_chain = Chain(source_chain.id)
        for ordinal, residue in enumerate(protein(old_chain), 1):
            old_label = f"{target_chain}{residue.id[1]}{residue.id[2].strip()}"
            copied = residue.copy()
            copied.id = (" ", ordinal, " ")
            new_chain.add(copied)
            output_mapping[old_label] = f"{source_chain.id}{ordinal}"
        normalized[0].add(new_chain)
        fixed[source_chain.id] = [
            int(output_mapping[mapped[source_chain.id + k[1:]]][1:])
            for k in validation["atom_selections"]
        ]
    lengths = [len(protein(c)) for c in normalized[0]]
    if len(set(lengths)) != 1:
        raise ValueError("Unequal subunit lengths prevent equivalent-position mapping")
    if len({tuple(v) for v in fixed.values()}) != 1:
        raise ValueError("Motif positions differ between equivalent subunits")
    observed = cofactors(structure)
    reconstructed = not observed
    if observed and len(observed) != cfg["order"]:
        raise ValueError("Partial cofactor inventory, refusing ambiguous reconstruction")
    used = set()
    for chain in normalized[0]:
        ref = next(r for r in cofactors(reference) if r.parent.id == chain.id)
        if observed:
            distances = [np.linalg.norm(coords(r).mean(0) - coords(ref).mean(0)) for r in observed]
            index = int(np.argmin(distances))
            if index in used or distances[index] > cfg["max_motif_rmsd_A"]:
                raise ValueError("Cofactor assignment inconsistent with aligned motif")
            used.add(index)
            cofactor = observed[index].copy()
            error = max(np.linalg.norm(cofactor[a.name].coord - a.coord) for a in ref)
            if error > cfg["max_motif_rmsd_A"]:
                raise ValueError("Cofactor atom displacement exceeds motif tolerance")
        else:
            cofactor = ref.copy()
        cofactor.id = ("H_FES", lengths[0] + 1, " ")
        chain.add(cofactor)
    write(normalized, destination)
    return dict(
        design=stem,
        source=str(path),
        metadata=str(sidecar),
        structure=str(destination),
        motif_rmsd_A=rmsd,
        fixed=fixed,
        original_to_output=mapped,
        output_to_canonical=output_mapping,
        cofactor_reconstructed=reconstructed,
        reconstruction_uncertainty_A=rmsd if reconstructed else None,
        canonical_rotation=rotation.tolist(),
        canonical_translation=translation.tolist(),
        model_metadata=metadata,
    )


def coords_array(points):
    return np.asarray(points, dtype=float)
