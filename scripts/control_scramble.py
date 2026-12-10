"""Scrambled-sequence negative control: does the predictor recover the DESIGN, or any symmetric input?

The validation runs give RF3 n identical chains plus the Fe2S2 composition and ask whether the prediction
returns to the designed ring. A prediction that comes back at 1 A is only evidence about the design if the
same call does NOT come back at 1 A for a sequence with the same composition and the same symmetry but no
designed fold. That is what this control tests, and nothing in the project has tested it yet.

It rewrites an existing rf3_inputs_<tag>.json in place of its sequences, so the control differs from the
real run in the sequence and nothing else: same chain count, same ligand chains, same CCD code, same
checkpoint, same fold call, same scoring path.

Two modes, and they answer different questions:

  shuffle   Composition-preserving permutation of the whole subunit. The Cys move, so any Cys-Fe geometry
            the prediction produces is accidental. Declared bonds are DROPPED in this mode -- a bond to a
            residue that is no longer a Cys is not a control, it is a different input. Answers: does the
            predictor need the designed sequence at all?

  fix-cys   Permutes only the non-Cys positions; the four Cys stay exactly where the design put them.
            Declared bonds are preserved, because they still point at Cys. Answers the sharper question:
            is the result driven by the designed fold, or by the Cys spacing plus the symmetry alone?

Run `shuffle` first. If it returns to the ring, the branch is void and `fix-cys` is moot.

usage (repo root, pinned RFD3 env active):
  python scripts/control_scramble.py --run-id et1_r10_o --tag ring_deep --mode shuffle --per-entry 1
  # then fold and score it exactly as a real run, under its own tag:
  python scripts/cluster/validate_designs.py --run-id et1_r10_o --prepare-only --tag ring_scramble  # NO
  # -- validate_designs.py regenerates inputs from LigandMPNN. Call rf3 directly on what this wrote:
  rf3 fold inputs=runs/et1_r10_o/validation/rf3_inputs_ring_scramble.json \
      out_dir=runs/et1_r10_o/validation/predictions_ring_scramble \
      ckpt_path=$RF3_CHECKPOINT skip_existing=True
  python scripts/compare_predictions.py --run-id et1_r10_o --context ring --tag ring_scramble

Interpretation, fixed before looking (this is the whole point of writing it down here):
  scrambles at >= 8 A chain RMSD      -> the predictor is responding to the designed sequence. The
                                         validation numbers mean what the project says they mean.
  scrambles within ~2 A of the designs -> RF3 returns the symmetric architecture for almost any input of
                                         this shape. Every chain-RMSD conclusion in the project is void,
                                         at both symmetries, and the branch stops.
  in between                           -> report the gap as the effect size. The designs are better than
                                         composition-matched noise by that margin and no more.
"""
import argparse
import json
import random
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--run-id", required=True)
parser.add_argument("--tag", required=True, help="source tag, e.g. ring_deep or assembly_shortlist")
parser.add_argument("--mode", choices=("shuffle", "fix-cys"), default="shuffle")
parser.add_argument("--per-entry", type=int, default=1, help="scrambles per source sequence")
parser.add_argument("--entries", default="", help="comma-separated source names (default: all)")
parser.add_argument("--out-tag", default="", help="output tag (default: <tag>_scramble or _scramblefix)")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

validation = Path("runs", args.run_id, "validation")
inputs_path = validation / f"rf3_inputs_{args.tag}.json"
index_path = validation / f"rf3_index_{args.tag}.json"
for p in (inputs_path, index_path):
    if not p.is_file():
        raise SystemExit(f"No such file: {p}\nRun the real validation for --tag {args.tag} first.")

source_inputs = json.loads(inputs_path.read_text())
source_index = {item["name"]: item for item in json.loads(index_path.read_text())}

wanted = {e.strip() for e in args.entries.split(",") if e.strip()}
if wanted:
    unknown = wanted - {e["name"] for e in source_inputs}
    if unknown:
        raise SystemExit(f"Not in {inputs_path}: {', '.join(sorted(unknown))}")

rng = random.Random(args.seed)
suffix = "scramble" if args.mode == "shuffle" else "scramblefix"
out_tag = args.out_tag or f"{args.tag}_{suffix}"

entries, index, identity = [], [], []
for source in source_inputs:
    if wanted and source["name"] not in wanted:
        continue
    protein = source["components"][0]
    sequence = protein["seq"]
    cys = [i for i, aa in enumerate(sequence) if aa == "C"]

    for replicate in range(args.per_entry):
        if args.mode == "shuffle":
            scrambled = list(sequence)
            rng.shuffle(scrambled)
        else:
            movable = [i for i in range(len(sequence)) if i not in set(cys)]
            pool = [sequence[i] for i in movable]
            rng.shuffle(pool)
            scrambled = list(sequence)
            for position, residue in zip(movable, pool):
                scrambled[position] = residue
        scrambled = "".join(scrambled)

        # A permutation that happens to reproduce the input is not a control.
        if scrambled == sequence:
            raise SystemExit(f"{source['name']}: shuffle returned the input sequence; raise --seed")
        assert sorted(scrambled) == sorted(sequence), "composition must be preserved"
        if args.mode == "fix-cys":
            assert [i for i, aa in enumerate(scrambled) if aa == "C"] == cys, "Cys must not move"

        name = f"{source['name']}__{suffix}{replicate}" if args.per_entry > 1 \
            else f"{source['name']}__{suffix}"
        entry = {"name": name,
                 "components": [{"seq": scrambled, "chain_id": list(protein["chain_id"])},
                                dict(source["components"][1])]}
        # Declared bonds survive only when the Cys they name have not moved.
        if "bonds" in source and args.mode == "fix-cys":
            entry["bonds"] = [list(b) for b in source["bonds"]]
        entries.append(entry)
        identity.append(100.0 * sum(x == y for x, y in zip(sequence, scrambled)) / len(sequence))

        meta = source_index.get(source["name"], {})
        index.append({"name": name,
                      "design": meta.get("design", source["name"]),
                      "rank": meta.get("rank", 0),
                      "header": f"scramble mode={args.mode} seed={args.seed} of {source['name']}",
                      "subunit_length": len(scrambled),
                      "confidence": float("nan"),
                      "scramble_of": source["name"],
                      "scramble_mode": args.mode})

if not entries:
    raise SystemExit("No entries selected.")

out_inputs = validation / f"rf3_inputs_{out_tag}.json"
out_index = validation / f"rf3_index_{out_tag}.json"
out_inputs.write_text(json.dumps(entries, indent=1))
out_index.write_text(json.dumps(index, indent=1))

print(f"{len(entries)} scrambled sequences ({args.mode}) -> {out_inputs}")
print(f"  index -> {out_index}")
print(f"  residual identity to the designed sequence: "
      f"{min(identity):.0f}-{max(identity):.0f}% (mean {sum(identity)/len(identity):.0f}%)")
print(f"  chains per entry: {len(entries[0]['components'][0]['chain_id'])} protein + "
      f"{len(entries[0]['components'][1]['chain_id'])} {entries[0]['components'][1].get('ccd_code')}")
print(f"  bonds declared: {'yes' if 'bonds' in entries[0] else 'no'}")
print(f"\nFold it with the SAME checkpoint and call as the real run:\n"
      f"  rf3 fold inputs={out_inputs} \\\n"
      f"      out_dir=runs/{args.run_id}/validation/predictions_{out_tag} \\\n"
      f"      ckpt_path=$RF3_CHECKPOINT skip_existing=True\n"
      f"  python scripts/compare_predictions.py --run-id {args.run_id} "
      f"--context {args.tag.split('_')[0]} --tag {out_tag}")
