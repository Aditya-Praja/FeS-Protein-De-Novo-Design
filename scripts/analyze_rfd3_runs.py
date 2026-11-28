"""Per-design and per-run analysis of RFD3 outputs, written to docs/analysis/.

usage: python scripts/analyze_rfd3_runs.py RUN_ID [RUN_ID ...]
Needs Biopython and numpy. Run from the repository root.

Besides RFD3's own metrics, it measures two things directly on the output structure:
  breaks      peptide breaks per chain (C(i)-N(i+1) > 1.8 A)
  contiguity  of native fixed-fragment neighbours (i, i+1), the fraction that sit at consecutive
              chain positions in the output (1.0 = fragment threaded intact; flank 0 has no pairs)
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
    """Residue numbers of chain A fixed by the specification (unindex ranges)."""
    numbers = []
    for part in spec["unindex"].split(","):
        part = part.strip()
        chain, rest = part[0], part[1:]
        if chain != "A":
            continue
        a, _, b = rest.partition("-")
        numbers += list(range(int(a), int(b or a) + 1))
    return numbers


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
    mapped = {}
    for r in motif["A"]:
        if r.id[1] in fixed and "CA" in r:
            d = np.linalg.norm(xyz - r["CA"].coord, axis=1)
            j = d.argmin()
            if d[j] < tol:
                mapped[r.id[1]] = (ca[j][0], ca[j][1])
    pairs = [(n, n + 1) for n in sorted(mapped) if n + 1 in mapped]
    ok = sum(1 for a, b in pairs if mapped[a][0] == mapped[b][0] and abs(mapped[a][1] - mapped[b][1]) == 1)
    return breaks / max(n_chains, 1), (ok / len(pairs) if pairs else None)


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
            breaks, contiguity = structure_checks(cif, prepared / "symmetric_motif.pdb", fixed)
            clashes = m["n_clashing.interresidue_clashes_w_sidechain"] + m["n_clashing.interresidue_clashes_w_backbone"]
            rows.append(
                dict(
                    run=run,
                    design=Path(f).parent.name,
                    order=cfg["order"],
                    radius_A=cfg["radius_A"],
                    length=cfg["length"],
                    flank=cfg.get("flank", 0),
                    conjoined=m["n_conjoined_residues"],
                    rfd3_chainbreaks=m["n_chainbreaks"],
                    insertion_rmsd_A=round(m["insertion_rmsd"], 2),
                    clashes=clashes,
                    helix=round(m["helix_fraction"], 2),
                    sheet=round(m["sheet_fraction"], 2),
                    breaks_per_chain=round(breaks, 1),
                    contiguity="" if contiguity is None else round(contiguity, 2),
                    usable=int(m["n_conjoined_residues"] == 0 and m["insertion_rmsd"] < CLEAN_INS_RMSD),
                    clean=int(m["n_conjoined_residues"] == 0 and m["insertion_rmsd"] < CLEAN_INS_RMSD and clashes == 0),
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
        "| run | symmetry | radius (Å) | length | flank | n | conjoined (median) | peptide breaks / chain | insertion RMSD (Å) | clashes | contiguity | usable | clean |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        rs = [r for r in rows if r["run"] == run]
        if not rs:
            continue
        r0 = rs[0]
        sym = "monomer" if r0["order"] == 1 else f"C{r0['order']}"
        radius = "–" if r0["order"] == 1 else f"{r0['radius_A']:g}"
        lines.append(
            f"| `{run}` | {sym} | {radius} | {r0['length']} | {r0['flank']} | {len(rs)} | {med(rs,'conjoined')} | "
            f"{med(rs,'breaks_per_chain')} | {med(rs,'insertion_rmsd_A')} | {med(rs,'clashes')} | {med(rs,'contiguity')} | "
            f"{sum(r['usable'] for r in rs)}/{len(rs)} | {sum(r['clean'] for r in rs)}/{len(rs)} |"
        )
    (out / "rfd3_run_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
