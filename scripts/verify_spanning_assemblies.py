"""Check assemblies whose Fe-S network spans the layers against physically meaningful thresholds.

usage: python scripts/verify_spanning_assemblies.py RUN_ID [RUN_ID ...]      (repo root)

The stack screen rejects an assembly only when atoms of adjacent layers come closer than clash_A
(default 1.5 A). Real heavy-atom contacts are about 3.2-4.0 A and a van der Waals overlap below
roughly 2.5 A is not physical, so "passed" at 1.5 A is a weak statement. This script reports, for each
assembly whose cluster network spans the layers, the actual closest approach between layers and the
ring's own neighbour-chain contacts, and counts how many survive stricter cutoffs.
"""
import json
import re
import sys
from pathlib import Path

CUTOFFS = (1.5, 2.0, 2.5, 3.0)


def latest(run, name):
    return Path(json.loads(Path("runs", run, f"{name}.json").read_text())["directory"])


def neighbour_min(ring_row):
    """Smallest backbone-contact count between chains that are neighbours around the ring."""
    chains = [m["chain"] for m in ring_row["monomers"]]
    by_pair = {frozenset(i["chains"]): i["contacts"] for i in ring_row["interfaces"]}
    return min(
        by_pair[frozenset((chains[i], chains[(i + 1) % len(chains)]))] for i in range(len(chains))
    )


def job_label(design):
    """job index from a design identifier like '<hash>_job_00003_job_00003_<run>_0_model_0'."""
    match = re.search(r"job_(\d+)", design)
    return f"job{int(match.group(1))}" if match else design[-8:]


def main(runs):
    for run in runs:
        rings = {r["design"]: r for r in json.loads((latest(run, "ring_evaluation") / "rings.json").read_text())}
        rows = json.loads((latest(run, "stack_evaluation") / "stacks.json").read_text())
        spanning = [r for r in rows if r["network_spans_layers"]]
        print(f"\n===== {run}: {len(spanning)}/{len(rows)} assemblies span the layers =====")
        if not spanning:
            continue
        survive = dict.fromkeys(CUTOFFS, 0)
        print(f"{'design':>8} {'rise':>5} {'twist':>6} {'minA(0/1)':>10} {'minA(0/2)':>10} "
              f"{'ringcontacts':>13} {'thickness':>10} {'ring ok':>8}  stack reasons")
        for row in sorted(spanning, key=lambda r: (-min(p["minimum_A"] for p in r["layer_pairs"] if p["layers"] == [0, 1]), r["rise_A"])):
            adjacent = min(p["minimum_A"] for p in row["layer_pairs"] if p["layers"][1] == p["layers"][0] + 1)
            skip = [p["minimum_A"] for p in row["layer_pairs"] if p["layers"] == [0, 2]]
            ring = rings[row["design"]]
            for cutoff in CUTOFFS:
                survive[cutoff] += adjacent >= cutoff and not ring["reasons"]
            stack_only = [x for x in row["reasons"] if x not in ring["reasons"]]
            print(f"{job_label(row['design']):>8} {row['rise_A']:>5} {row['twist_deg']:>6} {adjacent:>10.2f} "
                  f"{(skip[0] if skip else float('nan')):>10.2f} {neighbour_min(ring):>13} "
                  f"{ring['ring_thickness_CA_A']:>10.1f} {'yes' if not ring['reasons'] else 'NO':>8}  "
                  f"{'; '.join(stack_only)[:60]}")
        print("spanning assemblies that are clash-free at a minimum interlayer distance of:")
        for cutoff in CUTOFFS:
            print(f"   >= {cutoff} A: {survive[cutoff]}" + ("   <- current screen" if cutoff == 1.5 else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
