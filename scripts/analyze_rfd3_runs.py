"""Per-design and per-run analysis of RFD3 outputs, written to docs/analysis/.

usage: python scripts/analyze_rfd3_runs.py RUN_ID [RUN_ID ...]
Needs Biopython and numpy. Run from the repository root.

Besides RFD3's own metrics, it measures two things directly on the output structure:
  breaks      peptide breaks per chain (C(i)-N(i+1) > 1.8 A)
  contiguity  of native fixed-fragment neighbours (i, i+1), the fraction that sit at consecutive
              chain positions in the output (1.0 = fragment threaded intact; flank 0 has no pairs)
  mapped      fraction of fixed residues (CA) found in the output within 2 A
  motif_rmsd  CA RMSD of the mapped fixed residues after rigid superposition (fidelity of the motif)
RFD3 only reports conjoined residues / insertion RMSD for unindexed motifs; indexed-contig runs
leave those blank and are judged on the structure checks alone.
"""
import csv
import glob
import gzip
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

CLEAN_INS_RMSD = 1.5


def fixed_residues(spec):
    """Residue numbers of chain A fixed by the specification (from select_fixed_atoms keys)."""
    numbers = []
    for key in spec["select_fixed_atoms"]:
        if key[0] != "A" or not key[1:2].isdigit():
            continue
        a, _, b = key[1:].partition("-")
        numbers += list(range(int(a), int(b or a) + 1))
    return numbers


def kabsch_rmsd(p, q):
    p, q = p - p.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((p @ rot - q) ** 2).sum(1).mean()))


def structure_checks(cif_gz, motif_pdb, fixed, tol=2.0):
    with gzip.open(cif_gz, "rt") as handle:
        model = MMCIFParser(QUIET=True).get_structure("o", handle)[0]
    motif = PDBParser(QUIET=True).get_structure("m", motif_pdb)[0]
    ca = [(c.id, i, r["CA"].coord) for c in model for i, r in enumerate(r for r in c if r.id[0] == " " and "CA" in r)]
    xyz = np.array([x[2] for x in ca])
    breaks = 0
    for chain in model:
        res = [r for r in chain if r.id[0] == " " and "C" in r and "N" in r]
        breaks += sum(1 for a, b in zip(res, res[1:]) if np.linalg.norm(a["C"].coord - b["N"].coord) > 1.8)
    n_chains = len({c for c, _, _ in ca})
    # Output frames can be shifted by a rigid offset (RFD3 recentres), so map after removing the
    # centre-of-mass offset of the fixed CA atoms in the input versus the nearest output CA atoms.
    wanted = [(r.id[1], r["CA"].coord) for r in motif["A"] if r.id[1] in fixed and "CA" in r]
    offset = np.zeros(3)
    for _ in range(3):  # iterate: nearest CA, re-estimate the shift
        near = [xyz[np.linalg.norm(xyz - (c - offset), axis=1).argmin()] for _, c in wanted]
        offset = np.mean([c - n for (_, c), n in zip(wanted, near)], axis=0)
    mapped, pairs_xyz = {}, []
    for n, c in wanted:
        d = np.linalg.norm(xyz - (c - offset), axis=1)
        j = d.argmin()
        if d[j] < tol:
            mapped[n] = (ca[j][0], ca[j][1])
            pairs_xyz.append((c, xyz[j]))
    pairs = [(n, n + 1) for n in sorted(mapped) if n + 1 in mapped]
    ok = sum(1 for a, b in pairs if mapped[a][0] == mapped[b][0] and abs(mapped[a][1] - mapped[b][1]) == 1)
    rmsd = kabsch_rmsd(np.array([a for a, _ in pairs_xyz]), np.array([b for _, b in pairs_xyz])) if len(pairs_xyz) >= 3 else None
    thickness = float(np.ptp(xyz[:, 2]))  # CA extent along the ring axis (stacking needs rise >= this)
    return (
        breaks / max(n_chains, 1),
        (ok / len(pairs) if pairs else None),
        len(mapped) / max(len(wanted), 1),
        rmsd,
        thickness,
    )


def main(runs):
    rows = []
    for run in runs:
        manifest = json.load(open(f"runs/{run}/manifest.json"))
        cfg = manifest["config"]
        prepared = Path(manifest["inputs"])
        spec = next(iter(json.load(open(prepared / "inputs.json")).values()))
        fixed = fixed_residues(spec)
        for f in sorted(glob.glob(f"runs/{run}/rfd_outputs/job_*/*_model_*.json")):
            m = json.load(open(f))["metrics"]
            cif = f[:-5] + ".cif.gz"
            breaks, contiguity, mapped, motif_rmsd, thickness = structure_checks(cif, prepared / "symmetric_motif.pdb", fixed)
            conj = m.get("n_conjoined_residues")
            ins = m.get("insertion_rmsd")
            parts = [m.get("n_clashing.interresidue_clashes_w_sidechain"), m.get("n_clashing.interresidue_clashes_w_backbone")]
            clashes = None if any(x is None for x in parts) else sum(parts)
            usable = (
                mapped == 1.0
                and breaks <= 1
                and (conj is None or conj == 0)
                and (ins is None or ins < CLEAN_INS_RMSD)
                and (contiguity is None or contiguity >= 0.9)
            )
            blank = lambda x, nd=2: "" if x is None else round(x, nd)
            rows.append(
                dict(
                    run=run,
                    design=Path(f).parent.name,
                    order=cfg["order"],
                    radius_A=cfg["radius_A"],
                    length=cfg["length"],
                    flank=cfg.get("flank", 0),
                    indexed=int(bool(cfg.get("indexed", False))),
                    conjoined="" if conj is None else conj,
                    rfd3_chainbreaks=m.get("n_chainbreaks", ""),
                    insertion_rmsd_A=blank(ins),
                    clashes="" if clashes is None else clashes,
                    helix=blank(m.get("helix_fraction")),
                    sheet=blank(m.get("sheet_fraction")),
                    breaks_per_chain=round(breaks, 1),
                    contiguity=blank(contiguity),
                    mapped=blank(mapped),
                    motif_rmsd_A=blank(motif_rmsd),
                    thickness_A=blank(thickness, 1),
                    usable=int(usable),
                    clean=int(usable and clashes == 0),
                )
            )
    out = Path("docs/analysis")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rfd3_design_metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def med(rs, key):
        values = [r[key] for r in rs if r[key] != ""]
        return f"{st.median(values):g}" if values else "n/a"

    lines = [
        "| run | symmetry | radius (Å) | length | flank | placement | n | conjoined (median) | peptide breaks / chain | insertion RMSD (Å) | clashes | contiguity | motif RMSD (Å) | thickness (Å) | usable | clean |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        rs = [r for r in rows if r["run"] == run]
        if not rs:
            continue
        r0 = rs[0]
        sym = "monomer" if r0["order"] == 1 else f"C{r0['order']}"
        radius = "–" if r0["order"] == 1 else f"{r0['radius_A']:g}"
        lines.append(
            f"| `{run}` | {sym} | {radius} | {r0['length']} | {r0['flank']} | {'contig' if r0['indexed'] else 'unindex'} | {len(rs)} | {med(rs,'conjoined')} | "
            f"{med(rs,'breaks_per_chain')} | {med(rs,'insertion_rmsd_A')} | {med(rs,'clashes')} | {med(rs,'contiguity')} | {med(rs,'motif_rmsd_A')} | {med(rs,'thickness_A')} | "
            f"{sum(r['usable'] for r in rs)}/{len(rs)} | {sum(r['clean'] for r in rs)}/{len(rs)} |"
        )
    (out / "rfd3_run_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
