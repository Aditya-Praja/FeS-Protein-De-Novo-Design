"""Read out the scrambled-sequence control and apply the pre-registered rule.

The thresholds below were fixed before the arm was folded (cluster/slurm/scramble.sbatch header,
scripts/control_scramble.py docstring, and the project doc). This script only applies them, so the verdict
cannot drift with how the numbers happen to land.

usage (repo root, after cluster/slurm/scramble.sbatch finishes):
  python scripts/report_scramble.py

It reads docs/analysis/*_scramble*_validation.csv and compares chain_rmsd_A against the designed sequences
those scrambles were made from.
"""
import csv
import statistics as st
from pathlib import Path

# Pre-registered thresholds. See the sbatch header; do not edit these to fit a result.
DESIGN_DRIVEN_A = 8.0     # scrambles at or above this: the predictor needs the designed sequence
REPEATABILITY_A = 0.68    # mean |diff| of the same sequence folded twice (docs/analysis/fold_ledger.md)
NOT_A_GAP_A = 1.5         # a gap under this is inside instrument noise, so it is not a gap

# Designed chain RMSD of each scrambled source, from the runs that produced them.
# C4: logs/validate-18901060.out   D4: logs/validate-18901057.out
REFERENCE = {
    "9b3776015df9_job_00002_job_00002_et1_r10_o_0_model_0__seq18": 1.05,
    "9b3776015df9_job_00002_job_00002_et1_r10_o_0_model_0__seq4": 2.10,
    "9b3776015df9_job_00002_job_00002_et1_r10_o_0_model_0__seq21": 2.24,
    "job_00030__seq0": 1.46,
    "job_00030__seq1": 1.04,
    "job_00030__seq2": 1.31,
}

ARMS = [
    ("c4_shuffle", "C4 tetramer, full shuffle",
     "docs/analysis/et1_r10_o_ring_deep_scramble_validation.csv"),
    ("c4_fixcys", "C4 tetramer, Cys held fixed",
     "docs/analysis/et1_r10_o_ring_deep_scramblefix_validation.csv"),
    ("d4_shuffle", "D4 octamer, full shuffle",
     "docs/analysis/d4i_g14_len60_scale_assembly_shortlist_scramble_validation.csv"),
    ("d4_fixcys", "D4 octamer, Cys held fixed",
     "docs/analysis/d4i_g14_len60_scale_assembly_shortlist_scramblefix_validation.csv"),
]


def source_of(name):
    """'<source>__scramble0' or '<source>__scramblefix' -> '<source>'."""
    for marker in ("__scramblefix", "__scramble"):
        if marker in name:
            return name.split(marker)[0]
    return name


def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        try:
            rows.append((r["name"], float(r["chain_rmsd_A"])))
        except (KeyError, ValueError):
            rows.append((r["name"], None))
    return rows


found, all_scrambles, all_designs = [], [], []
for arm, label, path in ARMS:
    if not Path(path).is_file():
        print(f"  [missing] {arm}: {path}")
        continue
    rows = load(path)
    found.append((arm, label, rows))

if not found:
    raise SystemExit(
        "No scramble CSVs found. Run cluster/slurm/scramble.sbatch first, and if it ran on the\n"
        "cluster, pull or copy docs/analysis/*_scramble*_validation.csv back here."
    )

for arm, label, rows in found:
    print(f"\n=== {arm}: {label} " + "=" * max(0, 46 - len(arm) - len(label)))
    print(f"  {'scramble':<46} {'scram':>7} {'design':>7} {'gap':>7}")
    gaps = []
    for name, value in rows:
        src = source_of(name)
        ref = REFERENCE.get(src)
        short = name[-44:]
        if value is None:
            print(f"  {short:<46} {'--':>7} {ref if ref else '?':>7}   no prediction")
            continue
        if ref is None:
            print(f"  {short:<46} {value:>7.2f} {'?':>7}       ?   (source not in REFERENCE)")
            continue
        gaps.append(value - ref)
        all_scrambles.append(value)
        all_designs.append(ref)
        print(f"  {short:<46} {value:>7.2f} {ref:>7.2f} {value - ref:>+7.2f}")
    scored = [v for _, v in rows if v is not None]
    if scored:
        print(f"  median scramble {st.median(scored):.2f} A"
              + (f"   median gap {st.median(gaps):+.2f} A" if gaps else ""))

if not all_scrambles:
    raise SystemExit("\nNo scored folds. Check the .err file for the job.")

med_scram = st.median(all_scrambles)
med_design = st.median(all_designs)
gap = med_scram - med_design
worst = min(all_scrambles)

print("\n" + "=" * 68)
print("POOLED, all arms")
print(f"  scrambles      n = {len(all_scrambles)}   median {med_scram:.2f} A   best (lowest) {worst:.2f} A")
print(f"  their designs  median {med_design:.2f} A")
print(f"  gap            {gap:+.2f} A      (instrument noise is about {REPEATABILITY_A:.2f} A)")
print(f"  scrambles under 4.6 A: {sum(1 for v in all_scrambles if v < 4.6)}/{len(all_scrambles)}")

print("\nPRE-REGISTERED VERDICT")
if med_scram >= DESIGN_DRIVEN_A:
    print(f"  CLEARED. Median scramble {med_scram:.2f} A is at or above the {DESIGN_DRIVEN_A:.0f} A line.")
    print("  The predictor responds to the designed sequence, not to the symmetry of the input.")
    print("  Every chain-RMSD conclusion in the project stands as reported.")
elif gap < NOT_A_GAP_A:
    print(f"  FAILED. Scrambles land {gap:+.2f} A from their designs, inside instrument noise.")
    print("  RF3 returns this architecture for composition-matched noise, so chain RMSD is not")
    print("  evidence about the designs at either symmetry. Stop the branch and report this.")
else:
    print(f"  PARTIAL. Scrambles are {gap:+.2f} A worse than their designs but below the"
          f" {DESIGN_DRIVEN_A:.0f} A line.")
    print(f"  That gap IS the result and is the only claim available: the designs beat")
    print(f"  composition-matched noise by {gap:.1f} A, and no more. Report the gap, not the")
    print("  absolute RMSDs, and drop any wording implying the designs simply 'fold'.")
if worst < 4.6:
    print(f"\n  NOTE: at least one scramble reached {worst:.2f} A, under the 4.6 A design criterion.")
    print("  Report that single value explicitly whatever the median says -- it is the number a")
    print("  reviewer will find, and it bounds how much any individual passing fold can mean.")
