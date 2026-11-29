"""Summarize ring/stack screening and ranking for one or more runs.

usage: python scripts/summarize_ranking.py RUN_ID [RUN_ID ...]   (run from the repo root)
Shows, per run: ring-level failures, passing assemblies per design, the most common stack failure reasons,
the best assemblies by score and the spread of the pass criteria.
"""
import ast
import collections
import csv
import json
import statistics as st
import sys
from pathlib import Path


def latest(run, name):
    pointer = json.load(open(Path("runs") / run / f"{name}.json"))
    return Path(pointer["directory"])


def main(runs):
    for run in runs:
        print(f"\n===== {run} =====")
        rings = json.load(open(latest(run, "ring_evaluation") / "rings.json"))
        bad = [r for r in rings if r["reasons"]]
        print(f"ring evaluation: {len(rings) - len(bad)}/{len(rings)} designs have no ring-level failure")
        for r in bad:
            print("  ", r["design"][-34:], "->", "; ".join(r["reasons"])[:200])
        for r in rings:
            # Only chains that are neighbours around the ring: diagonal pairs (A/C, B/D) are 0 by geometry
            # and dragged the reported minimum to 0 for every design.
            chains = [m["chain"] for m in r["monomers"]]
            by_pair = {frozenset(i["chains"]): i["contacts"] for i in r["interfaces"]}
            neighbours = [
                by_pair[frozenset((chains[i], chains[(i + 1) % len(chains)]))]
                for i in range(len(chains))
            ]
            print(
                f"   {r['design'][-26:]}  symRMSD {r['symmetry_rmsd_A']:.3f}  neighbour contacts min/max "
                f"{min(neighbours)}/{max(neighbours)}  diameter {r['ring_diameter_CA_A']:.1f}"
                f"  thickness {r['ring_thickness_CA_A']:.1f}"
            )
        rows = list(csv.DictReader(open(latest(run, "ranked_candidates") / "all.csv")))
        per = collections.defaultdict(lambda: [0, 0])
        reasons = collections.Counter()
        for row in rows:
            per[row["design"]][1] += 1
            if row["passed"] == "True":
                per[row["design"]][0] += 1
            for reason in ast.literal_eval(row["reasons"] or "[]"):
                reasons[reason] += 1
        print(f"stack screening: {sum(v[0] for v in per.values())}/{len(rows)} assemblies pass")
        for design, (ok, n) in sorted(per.items()):
            print(f"   {design[-26:]}  {ok}/{n} pass")
        print("most common failure reasons:")
        for reason, n in reasons.most_common(6):
            print(f"   {n:3d}  {reason[:110]}")
        grid = collections.defaultdict(lambda: [0, 0])
        for row in rows:
            key = (row["rise_A"], row["twist_deg"])
            grid[key][1] += 1
            grid[key][0] += row["passed"] == "True"
        print("pass rate by (rise Å, twist °):", {k: f"{v[0]}/{v[1]}" for k, v in sorted(grid.items(), key=lambda kv: (float(kv[0][0]), float(kv[0][1])))})
        passing = sorted((r for r in rows if r["passed"] == "True"), key=lambda r: -float(r["score"]))
        print("top assemblies:")
        for r in passing[:5]:
            print(f"   score {float(r['score']):6.1f}  {r['design'][-26:]}  rise {r['rise_A']} twist {r['twist_deg']}  axial contacts {r['axial_contacts']}  Fe-network spans layers {r['network_spans_layers']}")
        spans = sum(1 for r in passing if r["network_spans_layers"] == "True")
        by_rise = collections.defaultdict(lambda: [0, 0, 0])  # rise -> [assemblies, pass, network spans]
        for row in rows:
            cell = by_rise[float(row["rise_A"])]
            cell[0] += 1
            cell[1] += row["passed"] == "True"
            cell[2] += row["network_spans_layers"] == "True"
        print("by rise (Å): assemblies / pass / Fe-S network spans layers:")
        for rise, (n, ok, sp) in sorted(by_rise.items()):
            print(f"   rise {rise:5.1f}: {n:3d} / {ok:3d} / {sp:3d}")
        print("fewest network components (1 = all clusters connected):", min(int(r["network_components"]) for r in rows))
        print(f"passing assemblies whose Fe–S network spans the layers: {spans}/{len(passing)}")


if __name__ == "__main__":
    main(sys.argv[1:])
