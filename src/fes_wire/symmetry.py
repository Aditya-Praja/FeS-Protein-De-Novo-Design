from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from .structures import read, empty, coords, protein, cofactors, transformed, CHAIN_IDS
from .geometry import z_rotation, contacts


def dihedral_frames(order):
    """Rotation frames of RFD3's Dn convention (rfd3.inference.symmetry.frames.get_dihedral_frames):
    for each i, the cyclic rotation R_i and R_i @ flip_i, with the 2-fold axis in the xy-plane at
    angle 360*i/order + 180/order degrees."""
    frames = []
    for i in range(order):
        angle = 2 * np.pi * i / order
        rot = np.array(
            [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        )
        phi = angle + np.pi / order
        axis = np.array([np.cos(phi), np.sin(phi), 0])
        frames.append(rot)
        frames.append(rot @ (-np.eye(3) + 2 * np.outer(axis, axis)))
    return frames


def prepare(cfg):
    context, motif = read(cfg["context"]), read(cfg["motif"])
    chains = [c for c in context[0] if protein(c)]
    if len(chains) != 1 or len(list(chains[0].get_atoms())) < 30:
        raise ValueError("RFD3 symmetry alignment requires one ASU with >=30 protein atoms")
    source = read(cfg["source"])
    for residue in chains[0]:
        ref = source[0][residue.parent.id][residue.id]
        for atom in residue:
            if atom.name not in ref or not np.allclose(
                atom.coord, ref[atom.name].coord, atol=0.001
            ):
                raise ValueError("Context differs from experimental source")
    if cofactors(context):
        raise ValueError("Context must contain protein only, cofactor comes from validated motif")
    chains[0].add(deepcopy(cofactors(motif)[0]))
    origin = coords(cofactors(motif)[0]).mean(0)
    orientation = Rotation.from_euler("xyz", cfg["orientation_deg"], degrees=True).as_matrix()
    # Dihedral (Dn): the first ring sits at +layer_gap/2 along the axis and its 2-fold mate at -layer_gap/2.
    height = cfg.get("layer_gap_A", 16.0) / 2 if cfg.get("dihedral") else 0.0
    translation = np.array([cfg["radius_A"], 0.0, height]) - orientation @ origin
    placed = transformed(context, orientation, translation)
    ring = empty()
    transforms = []
    if cfg.get("dihedral"):
        rotations = dihedral_frames(cfg["order"])
    else:
        rotations = [z_rotation(i * 360 / cfg["order"]) for i in range(cfg["order"])]
    for i, rotation in enumerate(rotations):
        chain = deepcopy(next(placed.get_chains()))
        chain.id = CHAIN_IDS[i]
        for atom in chain.get_atoms():
            atom.coord = rotation @ atom.coord
        ring[0].add(chain)
        transforms.append(
            dict(
                chain=chain.id,
                rotation=(rotation @ orientation).tolist(),
                translation=(rotation @ translation).tolist(),
            )
        )
    # RFD3 centers the full input protein COM. Match that convention explicitly.
    center = coords([a for c in ring[0] for r in protein(c) for a in r]).mean(0)
    ring = transformed(ring, np.eye(3), -center)
    for t in transforms:
        t["translation"] = (np.array(t["translation"]) - center).tolist()
    for i, a in enumerate(ring[0]):
        for b in list(ring[0])[i + 1 :]:
            count, _ = contacts(coords(a.get_atoms()), coords(b.get_atoms()), cfg["clash_A"])
            if count:
                raise ValueError(f"Prepared motifs overlap at {a.id}/{b.id}, adjust placement")
    return ring, transforms


def stack(ring, layers, rise, twist):
    """Apply T^k with Rz(k*twist) and k*rise along the canonical common z-axis."""
    if layers < 1 or rise <= 0:
        raise ValueError("Positive layer count and rise required")
    assembly, mapping = empty(), {}
    for layer in range(layers):
        copy = transformed(ring, z_rotation(layer * twist), np.array([0, 0, layer * rise]))
        for chain in list(copy[0]):
            original = chain.id
            chain.detach_parent()
            index = len(mapping)
            chain.id = CHAIN_IDS[index] if index < len(CHAIN_IDS) else f"L{layer}_{original}"
            mapping[chain.id] = dict(layer=layer, subunit=original)
            assembly[0].add(chain)
    return assembly, mapping
