"""Summarize RFD3 output metrics per run so control experiments can be compared.

usage: python scripts/summarize_rfd3_metrics.py RUN_ID [RUN_ID ...]
A design is "clean" when it has no conjoined residues, insertion RMSD < 1.5 A and no clashes.
"""
import glob
import json
import statistics as st
import sys

print(f"{'run':20s} {'n':>3s} {'conj(med)':>9s} {'breaks':>7s} {'ins_rmsd':>8s} {'clash':>6s} {'clean':>6s}")
for run in sys.argv[1:]:
    rows = []
    for f in sorted(glob.glob(f"runs/{run}/rfd_outputs/job_*/*_model_*.json")):
        m = json.load(open(f))["metrics"]
        rows.append(
            (
                m["n_conjoined_residues"],
                m["n_chainbreaks"],
                m["insertion_rmsd"],
                m["n_clashing.interresidue_clashes_w_sidechain"]
                + m["n_clashing.interresidue_clashes_w_backbone"],
            )
        )
    if not rows:
        print(f"{run:20s}  no outputs")
        continue
    clean = sum(1 for c, b, r, k in rows if c == 0 and r < 1.5 and k == 0)
    med = lambda i: st.median(x[i] for x in rows)
    print(f"{run:20s} {len(rows):3d} {med(0):9.0f} {med(1):7.0f} {med(2):8.2f} {med(3):6.0f} {clean:3d}/{len(rows)}")
