# Fold ledger — the single denominator table

Every validation fold in the project, one row per run. Machine-readable copy: `fold_ledger.csv`.
**Every percentage in the poster, abstract or paper must cite a row of this table.** No figure may pool
rows: the cohorts differ in symmetry, ring radius, subunit length, and in how their designs were selected.

Pass columns are all on `chain_rmsd_A`, the subunit fold metric, which is the only metric the native
controls qualified. `all three` means `chain_rmsd_A < 4.6` **and** `cys_fe_A < 2.8` **and**
`cluster_edge_A < 14.0` in the same fold.

## Designed sequences

| run | tag | sym | chains | r_ring | layer gap | subunit | designs gen. | designs folded | seqs | folds | < 4.6 Å | < 3.0 Å | all three |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `et1_r10_o` | `ring` | C4 | 4 | 10.0 Å | — | 100 res | 5 | 5 | 50 | 50 | 14 (28%) | 4 (8%) | 5 (10%) |
| `et1_r10_o` | `ring_deep` | C4 | 4 | 10.0 Å | — | 100 res | 5 | 1 | 32 | 32 | **20 (62%)** | 13 (41%) | 10 (31%) |
| `d4i_g14_len60_scale` | `assembly` | D4 | 8 | 11.0 Å | 14.0 Å | 60 res | 50 | 1 | 10 | 10 | 9 (90%) | 9 (90%) | 4 (40%) |
| `d4i_g14_len60_scale` | `assembly_bonded` | D4 | 8 | 11.0 Å | 14.0 Å | 60 res | 50 | 1 | 10 | 10 | 10 (100%) | 10 (100%) | 4 (40%) |
| `d4i_g14_len60_scale` | `assembly_shortlist` | D4 | 8 | 11.0 Å | 14.0 Å | 60 res | 50 | 8 | 24 | 24 | 8 (33%) | 5 (21%) | 3 (13%) |
| `d4e_small_probe` | `assembly` | D4 | 8 | 11.0 Å | 14.0 Å | 40 res | 1 | 1 | 1 | 1 | 1 | 0 | 0 |

Two further structures exist — `job_00016__seq0`, `job_00016__seq1` in `predictions_assembly/` — that no
`rf3_index_*.json` lists. They are **unscored** and are excluded from every denominator above.

## Native controls

Pre-registered criterion, fixed before any control was looked at: **qualifies if ≥ 2 of 3 natives return at
chain RMSD < 3.0 Å *and* angular error < 15°.** It is a conjunction, and both sets fail it.

| run | sym | chains | subunit | folds | chain RMSD | angular error | chain < 3.0 Å | pre-registered pass |
|---|---|---|---|---|---|---|---|---|
| `control_native_c4_rf3` | C4 | 4 | 99–110 res | 3 | 12.39 / 13.99 / 16.15 Å | 9.6 / 1.4 / 7.6° | 0 of 3 | **0 of 3** |
| `control_native_d4` | D4 | 8 | 50–75 res | 3 | 2.77 / **0.40** / 10.75 Å | 77.7 / 18.8 / 58.6° | **2 of 3** | **0 of 3** |

Octamer values are round 5's predictions re-scored in round 7c with the repaired `angular_error()`;
`control_native_d4_rf3/` holds that re-scoring's inputs and reuses `control_native_d4/predictions_control`,
which is why it has no predictions directory of its own.

**The two sets fail for different reasons, and the distinction is load-bearing.** The octamer set fails on
*angular error* while folding 2 of 3 subunits below 3 Å — `2Z4P` comes back at 0.40 Å. The tetramer set
fails on *chain RMSD* outright, at 12–16 Å. So:

- "0 of 6" is correct **only as a statement about assembly geometry**. Write the word *assembly* into it.
  Unqualified, it reads as a subunit claim and is then false: a reviewer opening
  `docs/analysis/control_native_d4.json` finds a native subunit at 0.40 Å.
- The *designs beat natives* comparison must stay **size-matched to the tetramer set**: at ~100 residues
  the three natives give 12.39–16.15 Å against `et1 job_00002` at ~1 Å. Do not place that claim beside
  "0 of 6", because the octamer half of the six is 50–75 residues and folds fine at the subunit level.
- The abstract's "three real proteins of the same size" is the tetramer set only. The octamers are
  50–75 res, which size-matches `d4i` (60 res), not `et1` (100 res). Each set matches its own branch;
  neither matches both.

## Project totals

- **129** predicted structures; **127** scored folds
- **109** distinct designed sequences (127 folds minus 10 re-folded C4 sequences and 10 re-folded as
  bonded; see below)
- **16** distinct backbones folded: 5 `et1_r10_o`, 10 `d4i_g14_len60_scale`, 1 `d4e_small_probe`
- Two symmetries, two ring radii, three subunit lengths

Correct headline form: *"127 scored folds across 109 designed sequences on 16 backbones, over two
symmetries."* Not "59", not "50", not "32" — each of those is one row.

## Why rows must not be summed

`ring` and `ring_deep` **overlap**. `ring_deep` folds all 32 sequences of `et1 job_00002`; `ring` folds the
top 10 of each of 5 designs, which includes the same 10 `job_00002` sequences. Verified identical:
same LigandMPNN headers, same confidences (0.9033 … 0.8904), byte-identical amino-acid sequences.
So `50 + 32 = 82` double-counts 10 sequences; the unique C4 count is 72 sequences in 82 folds.

`assembly` and `assembly_bonded` are the same 10 sequences of `job_00049` under two different
conditions — a paired comparison, not 20 independent folds.

## The pooled D4 figure, defined

"11 of 27 (41%)" in round 9 is **three folds per design across nine designs**: the 8 shortlist designs
(8/24) plus `job_00049`'s first three sequences (3/3). It is not the sum of any two rows above. Quote it
only with that construction stated, or quote the `assembly_shortlist` row instead.

## RF3 run-to-run repeatability — measured, by accident

The 10 shared C4 sequences were folded twice, in separate jobs, from identical input. The predictions
differ:

| seq | `ring` | `ring_deep` | abs. diff |
|---|---|---|---|
| 0 | 3.71 | 3.56 | 0.15 |
| 1 | 2.63 | 2.36 | 0.27 |
| 2 | 3.49 | 2.84 | 0.65 |
| 3 | 2.95 | 2.87 | 0.08 |
| 4 | 2.10 | 2.10 | 0.00 |
| 5 | 1.92 | 2.48 | 0.56 |
| 6 | 6.10 | 2.32 | **3.78** |
| 7 | 3.99 | 3.85 | 0.14 |
| 8 | 3.34 | 3.42 | 0.08 |
| 9 | 4.53 | 5.61 | 1.08 |

Mean absolute difference **0.68 Å**, median 0.21 Å, worst case **3.78 Å**. The two runs agree on the
< 4.6 Å call for 8 of 10 sequences. Both give 9 of 10 under 4.6 Å, but the medians differ (3.42 vs
2.85 Å).

Consequences, which apply to every number in this project:

1. **A single fold is not reportable to two decimal places.** The best-ever figures (1.04, 1.05 Å) carry
   an uncertainty of roughly ±0.7 Å, so they are "about 1 Å", not 1.05 Å.
2. The round-9 claim that round 7's 9/10 "replicates exactly" is true **of the count only**. The
   underlying per-sequence values are different predictions. Phrase it as a replicated count.
3. Any threshold-crossing claim about an individual sequence is unstable at the ~20% rate seen here.

This is the cheapest and most defensible methods result in the project and belongs in the main text.

## Scrambled-sequence control (round 10)

Composition-matched scrambles of the project's best sequences, folded through the identical call. Pass
columns are zero by design: that is the result.

| arm | sym | sources | folds | min | median | max | < 4.6 A |
|---|---|---|---|---|---|---|---|
| `ring_deep_scramble` | C4 | 3 | 6 | 10.89 | 14.57 | 38.34 | 0 |
| `ring_deep_scramblefix` | C4 | 3 | 3 | 11.14 | 11.59 | 12.31 | 0 |
| `assembly_shortlist_scramble` | D4 | 3 | 6 | 8.86 | 10.88 | 13.24 | 0 |
| `assembly_shortlist_scramblefix` | D4 | 3 | 3 | 9.61 | 11.06 | 11.48 | 0 |
| **pooled** | both | 6 | **18** | **8.86** | **11.52** | **38.34** | **0** |

Their 6 source sequences fold at 1.04-2.24 A: 6.62 A of empty space between the worst source design and
the best scramble. Paired by source, all 6 pairs move the same way: Wilcoxon W = 0, p = 0.0156, median gap
+9.98 A.

Scoped against the **full** design distribution, separation is conditional on the criterion rather than
complete. The C4 32-fold maximum is 11.16 A, above the 8.86 A scramble minimum, so 9 of 56 design folds
fall inside the scramble range -- all 9 already reported as failures. Since the criterion is 4.6 A and the
scramble minimum is 8.86 A, **every passing design is separated from every scramble by at least 4.26 A**.
All 56 designs vs all 18 scrambles: U = 30, p = 1.2e-9, AUC = 0.029.

These 18 folds are a **control**, not design validation, so they are excluded from the design denominators
above. Scored folds in all: 127 design + 18 scramble + 6 native = **151**.

The `source_log` field reads `logs/scramble-JOBID.out` until the successful job's id is filled in; the
first submission (19326078) died on an empty `CONDA_PREFIX` before folding anything.

## Cluster edge distances — two quantities, never one

`d_in` and `d_cross` are different measurements on different architectures and must always carry both a
subscript and an architecture name. All values below are **edge-to-edge**: the closest-atom distance
between two `FES` groups, measured on the designed backbone, not centroid-to-centroid. The 14 Å
electron-transfer cutoff is defined on edge distance, and the two differ by ~2–3 Å for a [2Fe–2S] cluster,
so a centroid separation under an edge-distance caption overstates the margin.

| quantity | architecture | r_ring | value | atom pair | centroid sep. | edge inset |
|---|---|---|---|---|---|---|
| **d_in** | C4 ring, `et1_r10_o` | 10.0 Å | **11.30 Å** | FE1 ↔ S2, adjacent chains | 14.14 Å | 2.84 Å |
| **d_cross** | D4 stack, `d4i_g14_len60_scale` | 11.0 Å | **11.62 Å** | FE1 ↔ FE1, across the layer gap | 14.02 Å | 2.40 Å |
| **d_in** | D4 stack, `d4i_g14_len60_scale` | 11.0 Å | **13.57 Å** | S2 ↔ S1, adjacent chains in one ring | 15.56 Å | 1.99 Å |

Centroid separations are the analytic ring geometry, `2·r·sin(π/4)`, and the measured layer gap 14.02 Å.
All four C4 in-ring edges are 11.30 Å; all values verified directly against
`runs/et1_r10_o/rfd_outputs/job_00002/…cif.gz` and
`runs/d4i_g14_len60_scale/rfd_outputs/job_00030/…cif.gz`.

Correct poster usage:

- C4 panel: *"adjacent cluster edges 11.3 Å apart (d_in, C4, r_ring = 10 Å)"*
- D4 panel: *"cross-ring edges 11.6 Å (d_cross), in-ring edges 13.6 Å (d_in), D4, r_ring = 11 Å"*

Both are **by construction**, on designed backbones. Neither is a predicted or measured property, and
neither panel may be captioned as a result.

## Errors this table was written to retire

| claim as written | status | correct form |
|---|---|---|
| "59 sequences generated on both symmetries" | **no row or sum produces 59.** Closest is 50 + 9, a pre-round-9 figure | "127 scored folds across 109 sequences" |
| "a single 50-fold validation, the largest in the project" | ambiguous | "the largest single job (50 folds, 5 designs); the largest single-design validation is 32 folds" |
| "20 of the 32 sequences of the 10 Å ring" | **correct** | cite the `ring_deep` row |
| "14/50 of the folds … get below 2.8 Å" | **wrong threshold.** 14/50 is the < 4.6 Å count; < 2.8 Å is 3/50 and < 3.0 Å is 4/50 | "14 of 50 below 4.6 Å (28%)" |
| "zero of the three real proteins of the same size are recovered" | undersells, and "same size" holds for the tetramers only | "0 of 3 tetramers and 0 of 3 octamers fail the pre-registered assembly criterion" |
| "fails to recover 3 of 3 native octamers and 3 of 3 native tetramers" | correct **for assembly**; false if read as subunit | insert "assembly" |
| "edges of the contacting clusters are 11.3 Å apart" + "cross-ring cluster edges at 11.6 Å" | two real, distinct quantities read as one | label `d_in` / `d_cross` with architecture |
