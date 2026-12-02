"""Summarise LigandMPNN sequence-design results per design, joined to the backbone screening metrics.

LigandMPNN writes one FASTA per design with its scores in the headers. This collects them, groups by design,
and joins each design's cross-ring interface size from the screening CSV, so the question "do the large
interfaces encode as well as the small ones?" can be answered directly.

usage (repo root, pinned env):
    python scripts/summarize_mpnn_sequences.py --run-id d4i_g14_len60_scale \\
        --stage ligandmpnn_dihedral_inputs --context assembly

Writes docs/analysis/<run>_mpnn_summary.{csv,md} and prints the table.

`sequence_recovery` is recovery against the sequence carried by the RFD3 backbone, which for de novo designs
is a placeholder rather than a native sequence. Treat it as a sanity check, not a quality score; `confidence`
and `ligand_interface_confidence` are the informative columns.
"""
import argparse
import csv
import glob
import json
import re
import statistics as st
from pathlib import Path

HEADER = re.compile(
    r", confidence=([\d.]+), ligand_interface_confidence=([\d.]+), "
    r"sequence_recovery=([\d.]+), ligand_interface_sequence_recovery=([\d.]+)"
)
HYDROPHOBIC = "AVLIMFWY"
# A natural globular protein runs about 7% glycine and 33% hydrophobic. Well above the first or below the
# second means the backbone demanded glycine, which is a backbone that will not fold, whatever its score.
GLY_WARN = 20.0
PHOBIC_WARN = 30.0


def composition(seq):
    """(% glycine, % hydrophobic, longest run of glycine) for one subunit sequence."""
    gly = 100 * seq.count("G") / len(seq)
    phobic = 100 * sum(seq.count(c) for c in HYDROPHOBIC) / len(seq)
    runs = re.findall(r"G+", seq)
    return gly, phobic, max((len(r) for r in runs), default=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", default="ligandmpnn_dihedral_inputs")
    parser.add_argument("--context", default="assembly")
    parser.add_argument("--metrics", default="docs/analysis/d4_design_metrics.csv",
                        help="screening CSV to join interface size from; skipped if absent")
    args = parser.parse_args()

    pointer = Path("runs", args.run_id, f"{args.stage}.json")
    folder = Path(json.loads(pointer.read_text())["directory"]) if pointer.is_file() else Path(
        "runs", args.run_id, args.stage)

    contacts = {}
    metrics = Path(args.metrics)
    if metrics.is_file():
        for row in csv.DictReader(open(metrics)):
            if row["run"] == args.run_id:
                contacts[row["design"]] = int(row["backbone_contacts_between_rings"])

    chains = {}
    for path in sorted(glob.glob(str(folder / "*" / args.context / "constraints.json"))):
        design = Path(path).relative_to(folder).parts[0]
        tied = json.loads(Path(path).read_text())["equivalent_positions"][0]
        chains[design] = len({label[0] for label in tied})

    rows = []
    for fasta in sorted(glob.glob(str(folder / "*" / args.context / "future_sequences" / "*.fa"))):
        design = Path(fasta).relative_to(folder).parts[0]
        text = Path(fasta).read_text()
        found = HEADER.findall(text)
        if not found:
            continue
        conf, lic, rec, lirec = ([float(x[i]) for x in found] for i in range(4))
        # The tied chains repeat one sequence; take a single subunit back out before scoring composition.
        lines = text.splitlines()
        subunits = [s[: len(s) // chains.get(design, 1)] for s in lines[1::2] if s.strip()]
        comp = [composition(s) for s in subunits] or [(float("nan"),) * 3]
        rows.append(dict(
            design=design,
            cross_ring_contacts=contacts.get(design, ""),
            n_sequences=len(found),
            pct_glycine_median=round(st.median(c[0] for c in comp), 1),
            pct_hydrophobic_median=round(st.median(c[1] for c in comp), 1),
            longest_gly_run_median=round(st.median(c[2] for c in comp)),
            confidence_median=round(st.median(conf), 4),
            confidence_min=round(min(conf), 4),
            confidence_max=round(max(conf), 4),
            ligand_interface_confidence_median=round(st.median(lic), 4),
            ligand_interface_confidence_min=round(min(lic), 4),
            sequence_recovery_median=round(st.median(rec), 4),
            ligand_interface_sequence_recovery_median=round(st.median(lirec), 4),
        ))
    if not rows:
        raise SystemExit(f"No FASTA headers found under {folder}/*/{args.context}/future_sequences/")

    rows.sort(key=lambda r: -(r["cross_ring_contacts"] or 0))
    out = Path("docs/analysis")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.run_id}_mpnn_summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "| design | cross-ring contacts | n | confidence median | ligand interface conf. | % Gly | % hydrophobic | foldable? |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        bad = r["pct_glycine_median"] > GLY_WARN or r["pct_hydrophobic_median"] < PHOBIC_WARN
        lines.append(
            f"| `{r['design']}` | {r['cross_ring_contacts']} | {r['n_sequences']} | "
            f"{r['confidence_median']:.3f} | "
            f"{r['ligand_interface_confidence_median']:.3f} | "
            f"{r['pct_glycine_median']:.1f} | {r['pct_hydrophobic_median']:.1f} | "
            f"{'**NO**' if bad else 'plausible'} |"
        )
    allconf = [r["confidence_median"] for r in rows]
    lines.append("")
    lines.append(f"{len(rows)} designs, {sum(r['n_sequences'] for r in rows)} sequences. "
                 f"Confidence median across designs {st.median(allconf):.3f}, "
                 f"range {min(allconf):.3f}–{max(allconf):.3f}.")

    try:
        from scipy.stats import spearmanr
        paired = [(r["cross_ring_contacts"], r["confidence_median"])
                  for r in rows if r["cross_ring_contacts"] != ""]
        if len(paired) >= 4:
            rho, p = spearmanr([x for x, _ in paired], [y for _, y in paired])
            lines.append(f"Interface size vs sequence confidence: Spearman {rho:+.2f}, p = {p:.3f} "
                         f"(n = {len(paired)}).")
        if len(rows) >= 4:
            rho, p = spearmanr([r["confidence_median"] for r in rows],
                               [r["pct_glycine_median"] for r in rows])
            lines.append(f"Sequence confidence vs % glycine: Spearman {rho:+.2f}, p = {p:.3f} "
                         f"(n = {len(rows)}). A positive value means confidence is tracking glycine, "
                         f"so rank designs by composition, not by confidence.")
    except ImportError:
        pass

    text = "\n".join(lines) + "\n"
    (out / f"{args.run_id}_mpnn_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
