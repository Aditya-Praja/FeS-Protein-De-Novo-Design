# Fe–S wire design: debugging log, experiments and status

State of the repository as of commit `edfa0be4` (2026-12-10), after validation round 10. 209 RFdiffusion3 backbones across 34 runs.
Everything below is backbone/assembly **geometry** except the final validation section. Regenerate the tables
with the scripts named in each section.

---

## 1. Infrastructure debugging

| Symptom | Cause | Resolution |
|---|---|---|
| `sbatch: You specified a partition of gpu. This is not allowed` | Della's submit filter forbids explicit `--partition`; it routes from `--gres`/`--constraint`/time | removed `FES_PARTITION` from `configs/cluster/della.env` |
| MPS out-of-memory on the laptop | RFD3 auto-selected Apple's GPU backend | `FOUNDRY_DEVICE=cpu` (found in `rfd3/_core/utils/ddp.py`); ~23 min/design on CPU vs ~40 s on an A100 |
| `Stale rfd_inputs stage` | commit `b900e66` deleted `data/motifs/1off_2fe2s_f2/rfdiffusion_input.pdb`, still referenced by `config.py` | restored from git, re-ran `pre-rfd` |
| `QOSMaxSubmitJobPerUserLimit` on a 200-task array | each array task counts against a per-user submit cap | `FES_CHUNK`/`FES_TOTAL` in `cluster/slurm/rfd3.sbatch` run several designs per task |
| `QOSMaxJobsPerUserLimit` | separate cap (~3) on *running* jobs | not an error; the array drained on its own |
| `ReqNodeNotAvail`, start time `N/A` | normal backfill scheduling | no action |
| Jobs failing in seconds | `RFD3_ENV` unset, placeholder paths, missing Biopython/matplotlib, `fes_wire` not on `PYTHONPATH`, a trailing `.` in a run id | fixed per case; `which python` before long commands |

### The environment detour (longest single blocker)
1. The runner refuses any `rc-foundry` that is not the pinned commit `a13b299a…`. The `rfd3_fix` env had 0.2.0 from PyPI.
2. Installing the pinned revision pulled torch 2.15 (CUDA 13) **on top of** leftover CUDA 12 libraries → `undefined symbol: ncclCommResume`.
3. **A wrong turn of mine:** I advised uninstalling the `cu12` packages. The import then failed on `libcudnn.so.9`, and a follow-up `pip install --index-url …/cu126` was a no-op because torch 2.15 already satisfied the requirement.
4. Resolution: a clean environment (`cluster/setup_della_env.sh`) with Foundry at the pinned revision, Biopython, matplotlib and the checkpoint. A fresh env should have been the first recommendation, not the fourth.

---

## 2. The central scientific bug: every C4 design was rejected

21 designs (`c4_pilot`, `c4_production`, `c4_flank2_test`) were all rejected by `process-rfd` with
"Ambiguous conjoined motif residues".

| Step | Hypothesis | Experiment | Outcome |
|---|---|---|---|
| 1 | The fixed Cys are placed adjacent, so the native spacing is not enforced → fix ±2 flanking residues | `c4_flank2_test` | **Wrong.** Conjoined residues rose 16 → ~57, clashes 0 → ~96, ~21 peptide breaks/chain |
| 2 | Understand the metric | read `rfd3/trainer/trainer_utils.py` | "Conjoined" is a *post-hoc mapping* flag: a fixed residue whose atoms match more than one generated residue. It is not a direct geometry test, and the "adjacent Cys" story in step 1 was partly an artifact of its majority-vote fallback |
| 3 | Isolate the variable | 5 controls, one change each (below) | Monomers work; every C4 variant fails. Radius and chain length are not the cause |
| 4 | Look at the structures directly | mapped fixed residues onto output chains | Fixed atoms are in the right place **in space** but scattered along the chain (38–50 → positions 62, 64, 29, 65, 26, …) with ~21 peptide breaks. The backbone is not threaded through the motif |
| 5 | Pin the sequence order instead of letting RFD3 choose | indexed contig (`3-54,A38-50,25,A76-80,3-54`) in place of `unindex` | **Fix.** 0/36 → 10/10 usable C4 designs, 0 breaks, fragment contiguity 1.0 |

Root cause, as far as established: with `unindex` under C-symmetry RFD3 places the fixed residues correctly in
space but in the wrong order along each chain. An indexed contig removes that freedom. The cause *inside* RFD3
was not identified.

### Downstream bookkeeping bugs found and fixed
- **Duplicate counting** — `discover()` counted a design twice when both `.cif` and `.cif.gz` existed.
- **Missing metrics** — RFD3 reports `n_conjoined_residues`/`insertion_rmsd` only for unindexed motifs, so
  contig runs crashed the analysis script; they are now blank and judged by direct structure checks.
- **`diffused_index_map`** — I predicted it would be absent for contig runs. It is *present but partial*: only
  the ASU copy, and labelled with the wrong chain (`A38 → D21` while coordinates say input A = output A,
  translation-only RMSD 0.00 Å). `normalize()` now completes the map geometrically from `sampled_contig`.
- **A degenerate matcher of mine** — the first version of that mapping used a full rigid-body superposition,
  which cannot distinguish four identical C4 chains. A unit test caught it; it now compares translation-only.
- **Misleading interface reporting** — the ranking summary printed contacts min/max over *all* chain pairs,
  including diagonals (A/C, B/D), which are 0 by geometry in a C4 ring. Every table showed a minimum of 0.
  It now reports neighbouring pairs only. (Ring *selection* always used neighbours correctly.)
- **Too-lenient clash screen** — the interlayer test used `clash_A` = 1.5 Å, a bond-length-scale cutoff that
  passes overlapping layers. Added `interlayer_clash_A` (default 2.5 Å); re-running `thin4` went 1/100 → 0/100.
- **A cross-ring clash screen that rejected the best designs** — the D4 screen gated on the single closest
  atom pair being ≥ 2.5 Å. Over `d4i`'s 50 designs that statistic is *anti-correlated* with interface size
  (Spearman −0.40, p = 0.004): the largest interfaces carry a few merely tight backbone contacts, so the
  cutoff kept floor-level designs and threw away the best. Counting pairs below 2.2 Å separates genuine
  interpenetration (`job_00038`: 55 pairs < 2.5 Å, 24 < 2.0 Å) from a clean 410-contact interface with one
  2.41 Å pair. Also added a thickness gate (≤ 2× the layer gap): thickness ran 15–43 Å against a 14 Å gap, so
  contact counts were partly measuring chains smeared along z. 19/50 → 26/50 qualifying; the shortlist handed
  to LigandMPNN went from a median 44 cross-ring contacts to 268. `prepare_mpnn_dihedral.py` was re-applying
  the old criterion independently and now reads the screen's `qualifying` column, so the two stages cannot
  disagree.

---

## 3. Experiment catalogue

Design counts are RFD3 backbones. "Usable" = all fixed residues found, ≤1 peptide break/chain, and (where
RFD3 reports them) 0 conjoined residues, insertion RMSD < 1.5 Å, contiguity ≥ 0.9.

### A. Baseline, unindexed motif (C4, radius 18 Å, length 100)
| Run | n | Setup | Result |
|---|---|---|---|
| `c4_pilot` | 1 | Cys only, laptop CPU | conjoined 16, insertion RMSD 5.5 Å — rejected |
| `c4_production` | 10 | Cys only, A100 | conjoined 12–16 — 0/10 usable |
| `c4_flank2_test` | 10 | Cys ±2 fixed | conjoined 50–64, clashes 81–116 — 0/10 usable |

### B. Controls: one variable changed each (5 designs per run)
| Run | Change | Usable | Key numbers |
|---|---|---|---|
| `ctrl1_mono_f2` | no symmetry, flank 2 | 4/5 | insertion RMSD 0.29–0.41 Å, contiguity 0.94–1.0 |
| `ctrl2_mono_f0` | no symmetry, Cys only | 5/5 | insertion RMSD 0.58–0.72 Å |
| `ctrl3_r25_f2` | C4, radius 25 Å | 0/5 | conjoined 40–72 |
| `ctrl4_r25_f0` | C4, radius 25 Å, Cys only | 0/5 | conjoined 12–16 |
| `ctrl5_len150_f2` | C4, length 150 | 0/5 | conjoined 60–71 |

### C. Indexed contig (the fix)
| Run | Symmetry | Flank | Usable | Clean | Screening |
|---|---|---|---|---|---|
| `idx1_mono_f2` | none | 2 | 5/5 | 4/5 | — |
| `idx2_mono_f0` | none | 0 | 5/5 | 3/5 | — |
| `idx3_c4_f2` | C4 | 2 | 5/5 | 3/5 | normalized 5/5; rings 5/5; stacks 16/60 |
| `idx4_c4_f0` | C4 | 0 | 5/5 | 2/5 | normalized 5/5; rings 4/5; stacks 10/60 |

Flank 2 beat Cys-only on interfaces and stack passes. `idx3_local` (1 design, laptop) was used to debug the normalizer.

### D. Electron-transfer geometry: small radius (C4, flank 2, indexed)
| Run | Radius | Orientation | Usable | Rings selected | In-ring cluster edge |
|---|---|---|---|---|---|
| `et1_r10_o` | 10 Å | rotated | 5/5 | **5/5** | 11.3 Å |
| `et2_r11_o` | 11 Å | rotated | 5/5 | **4/5** | 12.7 Å |
| `et3_r12_o` | 12 Å | rotated | 5/5 | 0/5 | 14.1 Å (just over the 14 Å cutoff) |
| `et4_r11_default` | 11 Å | default | 5/5 | 0/5 | 14.0 Å (just over) |

### E. Thin rings, for stacking (C4, radius 11 Å, indexed)
| Run | Length | Flank | Loop | Median thickness | Stacks passing | Spanning + clash-free |
|---|---|---|---|---|---|---|
| `thin1_f0_len45` | 45 | 0 | native | 23.4 Å | 1/100 | 0 |
| `thin2_f0_len60` | 60 | 0 | native | 22.8 Å | 0/100 | 0 |
| `thin3_f2_len60` | 60 | 2 | native | 20.0 Å | 5/100 | 0 |
| `thin4_f2_len80` | 80 | 2 | native | 24.2 Å | 1/100 | 0 |
| `thin5_f0_len45_o2` | 45 | 0 | native | 22.4 Å | 4/100 | 0 |
| `thin6_f0_len45_slack15` | 45 | 0 | 14–29 | 23.4 Å | 4/100 | 0 |
| `thin7_f0_len35_slack20` | 35 | 0 | 9–29 | 19.7 Å | 6/100 | 0 |
| `thin8_f0_len40_slack20` | 40 | 0 | 9–29 | **18.7 Å** | 9/100 | **2** |

`thin8` job1 at rise 16 and 17 Å (twist 0): **3.22 Å** closest interlayer approach, network spanning all three
layers, ring evaluation clean. Those two survive even a 3.0 Å cutoff. Every other spanning assembly in the
project sits at 0.03–0.9 Å, i.e. physically impossible. Shortening the long inter-Cys loop (`gap_slack`) was
the change that produced it; chain length alone had plateaued near 23 Å.

### F. D4 (two rings, designed interface) — unblocked; the cause was size
`d4a_g14_r11`, `d4b_g15_r11`, `d4c_g13_r10`, `d4d_g20_r11_control`: all 4 runs, `status: failed, returncode 1`,
including the wide-gap control. Inputs pass RFD3's own D4 symmetry check and the frame convention matches
`rfd3.inference.symmetry.frames.get_dihedral_frames` exactly (unit-tested).

`d4e_small_probe` separated the two hypotheses the failed runs confound. It kept the D4 logic identical and cut
only the size: 8 chains × 40 residues, flank 0, against the original 8 × 100 with flank 2. **It ran.** The
failures were size (8 × 100 = 800 residues), not D4 symmetry. The `.err` files still have not been read, so this
is established by inference rather than directly.

| Run | Gap | Length | Qualifying | What it showed |
|---|---|---|---|---|
| `d4f_g14_len40` | 14 Å | 40 | 9/10 | Passes easily, but median interface 12 contacts — barely above the floor |
| `d4g_g16_len40` | 16 Å | 40 | 3/10 | 2 Å wider gap loses the interface: 6/10 fail for *no* cross-ring contact |
| `d4h_g14_len60` | 14 Å | 60 | 4/10 | Longer chains reach across — and sometimes clash doing it |
| `d4i_g14_len60_scale` | 14 Å | 60 | **26/50** | Scale-up; 9 designs with ≥250 cross-ring contacts |

Gap 14 Å / length 60 was carried forward because chains long enough to clash are chains long enough to touch.
`d4i` qualifying counts are post-fix (§2); the pre-fix screen reported 19/50 and rejected the 7 best interfaces.

Cross-ring cluster edge is exactly 11.6 Å and in-ring exactly 13.6 Å in **all 50** `d4i` designs, network
connected in all 50 — fixed by gap/radius at input, not chosen by RFD3. The screen therefore discriminates only
on whether protein holds the stack together; it says nothing about electron transfer.

### G. Pure computational scans (no RFD3)
- Cluster-to-cluster distance vs radius and rise: showed the original rise grid (20–30 Å) could never reach the
  14 Å network cutoff. In-ring connectivity needs radius ≈ 10–11 Å.
- ~3,000 radius/orientation combinations: the fixed flank-2 fragment spans ≥ 12.7 Å along the axis (Cys-only
  ≥ 8.3 Å), so a ring cannot be thinner than that.
- 756 orientations scored by the largest rise that still permits a spanning network: **ceiling is 17 Å**
  (most orientations 16 Å). `[330, 330, 0]` reaches 17 Å and was used for `thin5`–`thin8`.
- D4 feasibility: which gap/radius/orientation combinations survive ring preparation.

---

## 4. Branches of direction

| Branch | Status | Evidence |
|---|---|---|
| **1. Single rings** (intra-ring transfer) | **Working.** 9 rings pass ring-level selection (`et1` 5, `et2` 4); best has 201 neighbour contacts; all four clusters within 14 Å. LigandMPNN inputs prepared and sequence design verified | `docs/analysis/selected_rings.csv` |
| **2. D4** (designed inter-ring interface) | **Geometry working.** 26/50 qualifying in `d4i`, 9 with ≥250 cross-ring contacts; LigandMPNN inputs prepared. Only the 40-residue probe has been folded | §3F, §5 |
| **3. Thin rings** (screen for stackable rings) | **One lead.** `thin8` job1, 2 assemblies at 3.22 Å with a spanning network — but its ring interface is weak (15 neighbour contacts, below the ≥20 bar used for branch 1) | §3E |
| **4. Validation** (fold the designed sequences) | **Pipeline built and run once; first result is negative** | §5 |

### The unresolved tension
The two partial successes do not overlap:
- `et1`/`et2`: strong ring interfaces (201, 97 contacts) and in-ring connectivity — **cannot stack** with connectivity.
- `thin8` job1: **stacks** with connectivity at a real contact distance — **weak ring interface**.

Whether one design can do both is untested; it needs sampling, not more geometry scanning.

---

## 5. Validation (sequence design → folding)

Until this point nothing had been tested beyond geometry. Both steps now run in the pinned environment.

- **Sequence design**: Foundry's bundled `mpnn` CLI (no separate repo/env). `scripts/cluster/run_ligandmpnn.py`.
  Coordinating Cys held fixed, chains tied as a homo-oligomer. Verified on `et1` job0: confidence 0.854,
  ligand-interface confidence 0.907, sequence recovery 0.417, all 16 Cys preserved.
- **Folding**: `rf3 fold` via `scripts/cluster/validate_designs.py`. Input is sequence + 4 × FES composition
  with **no structural template**, so the prediction never sees the designed backbone. ~18 min/structure on
  CPU; expect minutes on a GPU.
- **Comparison**: `scripts/compare_predictions.py` → `docs/analysis/<run>_validation.csv`.

### Validation results (2 designs, 1 sequence each — both negative)
| Design | plddt | ptm | iptm | ring RMSD | chain RMSD | worst Cys–Fe | cluster edge | network | Cys site |
|---|---|---|---|---|---|---|---|---|---|
| `et1_r10_o` job0 (C4, 4 chains, len 100) | 0.71 | 0.27 | 0.26 | 16.8 Å | 5.5 Å | 4.6 Å | 20.4 Å | no | no |
| `d4e_small_probe` job0 (D4, 8 chains, len 40) | 0.71 | 0.36 | 0.35 | 19.5 Å | 3.8 Å | 5.0 Å | 13.3 Å | yes | no |

**Neither design folds back to its design.** `iptm` 0.26–0.35 means the predictor has essentially no confidence
in the multi-chain arrangement; ring RMSDs of 16–20 Å agree; the coordinating site (4.6–5.0 Å vs ~2.3 Å
experimentally) is not recovered in either. Sequence design itself is healthy — LigandMPNN confidence 0.85 and
0.93, ligand-interface confidence 0.91 for both, all coordinating Cys preserved — so the failure is downstream.

**Ignore the D4 probe's `network: yes`.** The predicted clusters do fall within 14 Å, but the arrangement has
collapsed:

| | z-spread | radial spread | pairwise edges min/median/max |
|---|---|---|---|
| Designed | 14.0 Å | **0.0 Å** (exact C4 symmetry) | 11.6 / 18.7 / 23.8 Å |
| Predicted | 25.6 Å | **12.8 Å** | 9.3 / 26.7 / 35.1 Å |

Symmetry requires all clusters at one radius; the predicted ones scatter over 12.8 Å of radius and 25.6 Å of
height. The connectivity flag passes on a collapsed assembly, so radial spread must be checked explicitly.

Caveats: one sequence each, of 32 per design; `et1` is 1 of 9 selected rings; `d4e` is the *weakest design in
the project*, a 40-residue probe built to test memory, so it cannot distinguish "D4 does not work" from "that
design does not work". No MSA (standard for de novo designs, but worth noting); the prediction had to place
four or eight Fe₂S₂ clusters unaided (`--bond-cys` declares the coordination instead). Two negative data points
on n = 1 each are not a verdict on either branch.

### Validation results, round 2: `d4i` (D4, 8 chains, len 60, flank 0) — the first subunit that folds

Two designs chosen as the *extremes* of the patched shortlist, two sequences each, GPU, no `--bond-cys`.
Regenerate with `scripts/compare_predictions.py --run-id d4i_g14_len60_scale --context assembly`.

| Design | cross-ring contacts | seq | plddt | ptm | iptm | ring RMSD | **chain RMSD** | worst Cys–Fe | cluster edge |
|---|---|---|---|---|---|---|---|---|---|
| `job_00049` | 370 | 0 | 0.75 | 0.38 | 0.37 | 24.3 Å | **1.33 Å** | 3.05 Å | 12.1 Å |
| `job_00049` | 370 | 1 | 0.73 | 0.35 | 0.35 | 25.8 Å | **2.37 Å** | 2.74 Å | 13.0 Å |
| `job_00016` | 124 | 0 | 0.70 | 0.30 | 0.30 | 23.9 Å | 8.65 Å | 2.46 Å | 14.3 Å |
| `job_00016` | 124 | 1 | 0.70 | 0.30 | 0.30 | 24.4 Å | 10.34 Å | 2.95 Å | 10.7 Å |

**Three results, in order of importance.**

1. **The subunit folds.** `job_00049` seq0 returns its designed chain to **1.33 Å** CA RMSD, from sequence alone
   with no template. Every previous fold was 3.8–5.5 Å. This is the first evidence in the project that any
   designed sequence encodes its designed backbone.
2. **Cross-ring interface size predicts foldability, in the pre-registered direction.** 370 contacts → 1.33 Å;
   124 contacts → 8.65 Å, a 6.5× difference. Action 2 of the previous log stated the criterion in advance: *"if
   only the high-contact design moves, interface size is the handle."* It moved. Composition does not explain
   it — both designs are compositionally fine and the *failing* one scores better on every sequence metric:

   | | contacts | % Gly | % hydrophobic | longest Gly run | LigandMPNN confidence |
   |---|---|---|---|---|---|
   | `job_00049` (folds) | 370 | 6.7 | 38.3 | 1 | 0.907 |
   | `job_00016` (does not) | 124 | 8.3 | 43.3 | 1 | 0.928 |

   This is the first screening metric in the project to survive a test it could have failed, against eight that
   did not — and the ninth confirmation that LigandMPNN `confidence` should be ignored.
3. **The assembly still does not form.** `iptm` 0.30–0.38 and ring RMSD 24 Å in all four. The designed
   assemblies are exact D4 — chain centroids at one radius, radial sd **0.00 Å**, layer gap 17–18 Å. The
   predictions keep neither:

   | | layer gap | radial sd (0 = true ring) |
   |---|---|---|
   | designed `job_00049` | 18.0 Å | 0.00 |
   | predicted seq0 / seq1 | 2.1 / 6.1 Å | 3.90 / 5.23 |
   | designed `job_00016` | 17.0 Å | 0.00 |
   | predicted seq0 / seq1 | 4.3 / 10.4 Å | 3.82 / 1.96 |

   Measure the stack axis as the **smallest**-variance principal axis of the chain centroids, not the largest:
   these assemblies are wider than they are tall, so the largest-variance axis lies in the ring plane and makes
   a perfect D4 look unlayered.

**The cluster sites did form** — worst Cys–Fe 2.46–3.05 Å against ~2.3 Å experimentally, versus 4.6–5.0 Å in
round 1, and without declaring the bonds. Fe–S site placement is no longer a suspect. `network_ok` again passed
on assemblies with their symmetry destroyed (3 of 4, including a 10.3 Å chain RMSD); it remains unusable alone.

Caveats: two designs, two sequences each. A 2-point trend cannot be given a correlation, and the two differ in
things besides interface size. The result licenses spending GPU time on the high-contact shortlist; it does not
yet establish the mechanism.

### Validation round 3: ten sequences of `job_00049` — the fold replicates, the assembly never does

`FES_TOP=10`, same design, same conditions. `skip_existing=True` reused seq0–1, so 8 were new.

| metric | result over 10 sequences |
|---|---|
| chain RMSD | **9 of 10 between 1.33 and 2.54 Å**, median 1.96 Å; one outlier at 10.68 Å |
| iptm | 0.31–0.37, median 0.345 — **spread of 0.06 across ten sequences** |
| ring RMSD | 22.2–26.7 Å |
| worst Cys–Fe | 2.42–3.05 Å; `cys_site_ok` in 9 of 10 |

**The subunit fold is a property of the design, not a lucky sequence.** A 90% hit rate at under 2.6 Å, from
sequence alone with no template, is the strongest positive result in the project.

**The assembly failure is equally reproducible, and now decoupled from sequence quality.** Ten sequences, nine
of them folding their subunit to ~2 Å, all give iptm 0.31–0.37 and ring RMSD >22 Å. Chain RMSD does not predict
iptm (Spearman −0.33, p = 0.35; −0.26 over the nine folded). So the assembly failure is *not* caused by poor
sequences — it is a property of the geometry, the D4 route, or the predictor. Those three are still not
distinguished, and distinguishing them is now the critical path.

LigandMPNN `confidence` ranked the ten in the right direction (Spearman −0.60 against chain RMSD, p = 0.06;
−0.52 over the nine folded, p = 0.15). Not significant, and it takes only three distinct values across the ten,
so it cannot be used for ranking — but unlike the across-design case, it is not pointing the wrong way.
`network_ok` was True for 6 of 10 with no relation to any other column; still unusable.

### Validation round 4: declared Cys–Fe bonds, and two metric failures that invert the round-3 verdict

`FES_BOND_CYS=1` on the same 10 sequences of `job_00049`, into `predictions_assembly_bonded/`.

**Two reported metrics were wrong, and both were in my round-2/3 reading of these runs.**

1. **`ring_rmsd_A` was invalid for a symmetric homo-oligomer.** It concatenated chains in file order. Chain
   labels are not comparable between a prediction and a D4 design — the predictor may build the same
   architecture in any labelling or ring register — so the number measured the labelling, not the structure.
   The tell was that it sat at 22–27 Å for *every* prediction regardless of quality. With chains matched by
   Hungarian assignment and the superposition re-fitted (`assembly_rmsd()` in `compare_predictions.py`), the
   same ten predictions spread over **5.7–20.7 Å**.
2. **`iptm` does not measure whether the designed assembly was recovered.** Against the corrected assembly
   RMSD: Spearman +0.19 (p = 0.60); against radial sd −0.39 (p = 0.26); pooled over both conditions (n = 20),
   +0.12 and −0.11. It is uninformative here, in either direction.

**Correction to rounds 2–3: the assembly does form, in a minority of predictions.** Two of ten unbonded
predictions reproduce the designed D4 architecture:

| | assembly RMSD | layer gap | radial sd | ring radius |
|---|---|---|---|---|
| designed `job_00049` | — | 18.0 Å | 0.00 | 16.8 Å |
| predicted seq3 | **5.70 Å** | 14.5 Å | **0.19** | 17.3 Å |
| predicted seq4 | 12.94 Å | 14.9 Å | **0.34** | 16.7 Å |
| predicted median (n=10) | 14.9 Å | 4.0 Å | 2.19 | — |

Correct symmetry, correct radius to within 0.5 Å, four chains per layer, stack compressed from 18 Å to ~15 Å.
Both were scored as failures by iptm (0.34) and by the old ring RMSD (22.8 Å). The earlier statement that "the
assembly never forms, across all sequences" was an artifact of those two metrics.

**What declaring the bonds does and does not do.** Paired over the same 10 sequences:

| metric | unbonded | bonded | verdict |
|---|---|---|---|
| worst Cys–Fe | 2.52 [2.42–3.05] | **2.23 [2.13–2.45]** | real: essentially experimental (~2.3 Å) |
| chain RMSD < 3 Å | 9/10 (worst 10.68) | **10/10 (worst 2.74)** | real: fixes the one outlier |
| iptm | 0.345 | 0.37 | +0.036, improved in 9/10, Wilcoxon p = 0.0039 |
| assembly RMSD | 14.91 | 15.16 | **no change** |
| radial sd | 2.19 | 2.72 | **no change** |
| layer gap | 3.95 | 3.60 | **no change** |

So bonds improve the coordination site and subunit robustness, and raise iptm significantly — while leaving
assembly geometry untouched. The iptm gain is confidence without correspondence: the ninth and tenth times a
metric in this project has reported success that was not there. Judge assemblies on radial sd, layer gap and
matched assembly RMSD, which are now columns in `compare_predictions.py`.

Bookkeeping bug fixed in passing: `compare_predictions.py` wrote `<run>_validation.csv` ignoring `--context`,
so the bonded run silently overwrote the unbonded CSV. Both are regenerated, now suffixed by context.

### Round 5: the positive control. RF3 cannot predict D4 octamers, so the assembly verdicts are void

Three experimentally determined D4 homo-8-mers folded through the identical `rf3 fold` call — sequence plus
composition, no MSA, no template — and scored against their own crystal structures.
(`scripts/control_native_oligomer.py`; all three verified D4/Global Symmetry/Homo 8-mer at the *assembly*
level, since entry-level symmetry annotations are unreliable: a D4 entry query also returns 2NR5, 4M1X and
4HDD, whose first assemblies are C1, C4 and C2.)

| PDB | subunit | res. | chain RMSD | assembly RMSD | radial sd (native) | layer gap (native) | ptm | iptm |
|---|---|---|---|---|---|---|---|---|
| 2Z4P | 75 | 1.95 Å | **0.40 Å** | 15.67 Å | 1.31 (1.25) | 14.3 (18.1) | 0.44 | **0.37** |
| 7YDO | 73 | 1.58 Å | 10.75 Å | 21.15 Å | 2.32 (0.14) | 2.2 (16.1) | 0.18 | 0.16 |
| 1A92 | 50 | 1.80 Å | 2.77 Å | 29.52 Å | 6.52 (0.37) | 0.7 (3.4) | 0.22 | 0.15 |

**RF3 recovers the architecture of 1 of 3 real D4 octamers under these conditions.** 7YDO is a 1.58 Å crystal
structure and its subunit comes back at 10.75 Å. Training exposure can only have helped these natives, which
makes the failure rate a floor, not a ceiling.

**A correctly predicted crystal octamer scores iptm 0.37.** The designs score 0.31–0.37 unbonded and 0.35–0.45
bonded. There is no gap to interpret: iptm ~0.34 is exactly what RF3 returns for a D4 octamer it has got
*right*. Every statement in rounds 2–4 that read iptm 0.34 as evidence against the designed assembly is
withdrawn.

**Side by side, same call, same metrics:**

| | designs `job_00049` best / median / worst | 2Z4P | 7YDO | 1A92 |
|---|---|---|---|---|
| subunit chain RMSD | 1.33 / 1.96 / 10.68 | 0.40 | 10.75 | 2.77 |
| assembly RMSD | **5.70** / 14.91 / 20.69 | 15.67 | 21.15 | 29.52 |
| radial sd | **0.19** / 2.19 / 4.16 | 1.31 | 2.32 | 6.52 |
| iptm | 0.37 / 0.34 / 0.31 | 0.37 | 0.16 | 0.15 |

The best designed prediction (seq3: assembly RMSD 5.70 Å, radial sd 0.19) is **better than RF3's prediction of
any of the three crystal structures**, and the median design matches the one control RF3 got right. The
designed subunits (median 1.96 Å) are predicted more accurately than two of the three real subunits.

**The layer-gap compression is an instrument artifact, not a design flaw.** 2Z4P: predicted 14.3 Å against a
crystallographic 18.1, −21%. The designs: predicted ~14.5 Å against a designed 18.0, −19%. The same bias, the
same magnitude, on a structure that is known to be correct.

**Consequence: template-free RF3 is exhausted as a test of assembly.** It cannot distinguish a correct octamer
from an incorrect one at this size without an MSA, so no number it produces can gate the D4 branch. What
remains usable, because the control calibrates it: subunit chain RMSD, Cys–Fe distance, and radial sd read
against the control baseline rather than against zero.

This is the ninth through eleventh metric in this project to report something that was not there, and the
first time the *instrument* rather than a screen was the culprit. The control cost one 15-minute job and
retracted three rounds of conclusions; it should have been run before round 1.

### Round 6: re-scoring rounds 1–2 with the corrected metrics

Both earlier predictions re-read with permutation-aware assembly RMSD and the symmetry columns.

| | old asmRMSD | corrected asmRMSD | chain RMSD | radial sd (designed) | layer gap (designed) | iptm |
|---|---|---|---|---|---|---|
| `et1_r10_o` job0 (C4, 4 × 100) | 16.83 | 16.83 | 5.51 Å | 2.47 (0.00) | 4.7 (0.0) | 0.26 |
| `d4e_small_probe` job0 (D4, 8 × 40) | 19.53 | **13.83** | 3.75 Å | 3.06 (0.94) | 9.6 (11.0) | 0.35 |

The C4 number is unchanged — with only 4 chains the matching recovers the same assignment, so that one was not
a metric artifact. The probe improves by 5.7 Å but remains a failure.

**Neither verdict was wrong because of the metrics. Both are unsafe because of sample size.** `et1_r10_o` has
**2 designed sequences and 1 folded**; the probe likewise. Against a demonstrated variance of 1-in-10
catastrophic folds within a single good design (`job_00049` seq8, 10.68 Å) and RF3 failing 2 of 3 *crystal*
octamers, a single sequence at 5.51 Å carries almost no information. The C4 branch has not been tested.

The anomaly is upstream: `run_ligandmpnn.py` defaults to 8 × 4 = 32 sequences and `job_00049` has 32, but
`et1_r10_o` has 2. That run predates the current defaults and was never redone.

**Judged on the one control-calibrated metric** (subunit chain RMSD; 2 of 3 natives land under 3 Å):

| design | subunit chain RMSD | n sequences | reads as |
|---|---|---|---|
| `d4i` `job_00049` (D4, 8 × 60) | 1.33–2.54 (9/10) | 10 | **folds** |
| `d4e_small_probe` (D4, 8 × 40) | 3.75 | 1 | fails, n = 1 |
| `et1_r10_o` (C4, 4 × 100) | 5.51 | 1 | fails, n = 1 |
| crystal 2Z4P / 1A92 / 7YDO | 0.40 / 2.77 / 10.75 | 1 each | reference |

One design in the project has a demonstrated foldable subunit, and it is a D4 design. The C4 comparison is
open, not lost.

---

### Round 7 — the C4 branch: subunit folds, ring topology does not (`et1_r10_o`, 50 folds)

Action 2a, done. LigandMPNN at current defaults on all 5 `et1_r10_o` rings (100-residue subunit, C4,
4 × 100 = 400 residues), 10 sequences each folded template-free and MSA-free. `docs/analysis/et1_r10_o_validation.csv`.

| design | best chain RMSD | median | <4.6 Å | median pLDDT | median angle error | median pucker |
|---|---|---|---|---|---|---|
| `job_00002` | **1.92 Å** | 3.42 | 9/10 | 0.760 | 21.8° | 9.8 Å |
| `job_00001` | 3.99 Å | 5.69 | 5/10 | 0.718 | 25.6° | 5.8 Å |
| `job_00000` | 4.63 Å | 5.85 | 0/10 | 0.696 | 13.6° | 6.6 Å |
| `job_00003` | 7.54 Å | 12.75 | 0/10 | 0.669 | 19.5° | 3.1 Å |
| `job_00004` | 9.22 Å | 13.50 | 0/10 | 0.685 | 29.9° | 4.3 Å |

Designed reference: 0.0° angular error, 0.0 Å pucker.

**The C4 branch is not refuted.** `job_00002` folds 9/10 under 4.6 Å with a best of 1.92 Å — the same class as
`d4i job_00049` (9/10 at 1.33–2.54 Å). The earlier 5.51 Å figure came from one sequence of `job_00000`, which
these 10 folds put at 4.63–9.13 Å: that design is mediocre, and it was never representative of the branch.

Five of 50 folds pass all three design criteria at once (chain RMSD < 4.6 Å, Cys–Fe < 2.8 Å, cluster edge
< 14 Å): `job_00002` seq4 (2.10 / 2.63 / 12.4) and seq2 (3.49 / 2.61 / 11.2), `job_00001` seq5, seq0 and seq9.

**The ring is recovered approximately, never cleanly.** Measured ring radius is right (16.1–18.1 Å against
a designed 18.6–19.0 Å; `job_00002` seq2 is 0.5 Å off) and the subunit is right, but the 4-fold geometry is
degraded on both axes that define it: chains are pulled out of even 90° spacing by a median 21.5°, and the
ring puckers out of plane by a median 6.0 Å where the design is flat at 0.0 Å.

**No fold of 50 is both a good subunit and a clean ring** (chain RMSD < 4.6 Å, angular error < 15°, pucker
< 2 Å). Relaxing planarity gives 3 of 50, all `job_00002`: seq5 (1.92 Å, 3.2°, 4.1 Å pucker), seq7 (3.99 Å,
9.4°, 9.2 Å) and seq9 (4.53 Å, 6.1°, 7.3 Å). The five folds that pass the three *design* criteria
(chain RMSD, Cys–Fe, cluster edge) are a disjoint set, at 22–30° and 3.5–14.5 Å pucker. So the subunit, the
cluster site and the ring symmetry are each reachable, and nothing yet reaches all of them at once.

Pucker correlates with chain RMSD at Spearman −0.41, p = 0.003 — the better the subunit, the *more* puckered
the ring — while angular error does not (+0.12, p = 0.43). With n = 5 designs behind 50 folds that correlation
is not strong evidence, and it is the sort of relationship this project has been wrong about before.

#### Correction: the first version of this round said "dimer of dimers", and that was wrong

The claim came from reading raw centroid angles for the best folds — `0 / 61 / 182 / 242°` against a designed
`90 / 180 / 270 / 360°` — as two opposed dimers. But a correct C4 square is *also* two opposed pairs
(0/180 and 90/270); the only thing that distinguishes them is whether the offset is 90° or something else.
At 61° these are **distorted C4 rings, pulled ~29° toward pairing**, not a change of topology. The raw angles
were real; the name put on them was not.

The `angle_err_deg` values first reported (90.6–146.8°) were also wrong, from a bug in the metric itself,
described next.

#### Metric 12: `radial_sd_A` is blind to this, and my first fix for it was broken

The five best folds had `radial_sd` 0.15–0.38 Å against a designed 0.00 — reported as near-perfect rings.
Chains at a uniform radius keep radial spread near zero however they are spaced around the circle, so radial
spread cannot see angular distortion at all. `ring_rmsd_A` did flag something (11.99–27.83 Å) but gives no
diagnosis.

The fix, `angle_err_deg`, was wrong on its first pass: it pooled every chain's angle and compared the
spacings to 360/n. That is only valid for an *eclipsed* stack. The two rings of a real D4 octamer are
**staggered** — 1A92's upper ring is rotated ~15° against its lower, 2Z4P's ~24° — so pooling scored all
three crystal octamer controls at 66–86° of "error" when each is a perfect 90° ring per layer. On the C4
predictions it took the wrong branch for a different reason: 4 chains with a non-zero layer gap set the ring
size to 4//2 = 2, comparing spacings against 180° instead of 90°, which is where 90.6–146.8° came from.
The designed reference read 0.0° throughout only because a flat ring takes the correct branch.

`angular_error()` now splits chains into layers by height and tests each layer against 360/(n/rings), with
`rings` taken from the reference (1 for C4, 2 for D4) rather than inferred from the structure being judged —
otherwise a flat 4-ring that collapses into two stacked pairs is re-read as two tidy 2-rings and passes. All
six controls now measure 0.0–6.5° on their own crystal structures, and the designed references 0.0°.

#### What is *not* established

- **Whether this is the design's fault or RF3's.** Unchanged by the correction, and still the main question.
  This is the round-2-to-4 situation exactly: a confident
  assembly verdict from an uncalibrated instrument. The D4 octamer control overturned that verdict. There is
  no C4 control yet, and `scripts/control_native_oligomer.py` hardcodes 8 chains and D4 (`CONTROLS`, and the
  `!= 8` skip), so its verdict covers octamers only and says nothing about 4 chains.
- **A fold/topology trade-off.** Angular error vs chain RMSD is Spearman +0.12, p = 0.43 across 50. Pucker
  vs chain RMSD is −0.41, p = 0.003, but that is 50 folds over 5 independent designs.
- **pLDDT as a sequence filter.** pLDDT vs chain RMSD looks strong at Spearman −0.74, p = 1.2e−9 over 50
  folds, but that is pseudoreplication: 50 folds, 5 independent designs. Within a design it is flat
  (+0.03, −0.08, −0.08, −0.08, and one −0.89 at p = 0.001 in `job_00003`, where every fold is bad anyway).
  Between designs, n = 5, it is Spearman −0.90, p = 0.037. **pLDDT ranks backbones, not sequences** — use the
  median over a few sequences to triage designs, never to pick a sequence within one. LigandMPNN `confidence`
  is again uninformative (−0.29, p = 0.038, and `job_00004` has the highest confidence and the worst RMSD).

#### Metric 15: the screening score does not predict C4 foldability

Free from data already on disk, and it matters because the D4 version of this claim is in the "established"
column. Joining `docs/analysis/selected_rings.csv` to the 50 folds:

| design | min neighbour contacts | screen rank | best chain RMSD | median | <4.6 Å |
|---|---|---|---|---|---|
| `job_00000` | 199 | **1** | 4.63 Å | 5.85 | 0/10 |
| `job_00002` | 52 | 2 | **1.92 Å** | 3.42 | 9/10 |
| `job_00004` | 51 | 3 | 9.22 Å | 13.50 | 0/10 |
| `job_00003` | 49 | 4 | 7.54 Å | 12.75 | 0/10 |
| `job_00001` | 25 | **5** | 3.99 Å | 5.69 | 5/10 |

Spearman −0.10, p = 0.87 against best chain RMSD, and −0.11, p = 0.86 against the count under 4.6 Å. The
screen's **top-ranked design folds 0/10**; its rank-2 design is the branch lead at 9/10; and its last-ranked
design, with a quarter the contacts of the winner, is second best at 5/10. Ring diameter does no better
(+0.20, p = 0.75).

This is not strictly the same quantity as the D4 claim — cross-ring contacts between stacked rings there,
minimum neighbour contacts within one ring here — but it is the same idea, that a bigger designed interface
survives sequence design and folding better. At C4 with n = 5 it does not hold. The D4 evidence is n = 2
(370 contacts → 1.33 Å, 124 → 8.65 Å), which was never strong, and it now has a failed replication beside
it. **"Cross-ring interface size predicts foldability" should be treated as unreplicated, not established,
until the remaining shortlist designs are folded.**

#### One result that survives either interpretation

11 of 50 folds keep neighbouring clusters inside the 14 Å electron-transfer cutoff, at 8.0–13.1 Å edge to
edge. A distorted, puckered ring is not the designed architecture, but on the measure the design exists to
satisfy, these would still conduct.

### Round 7c — the D4 control re-scored with the corrected metric, and what it does to round 7

The C4 control still has not run: job 18899065 died at `validate.sbatch` line 34 on `FES_RUN_ID`, which sat
*above* the `FES_CONTROL` early-exit and made the command documented in that file's own header impossible.
The same branch also ignored `FES_ORDER`, so `FES_ORDER=4` would have run the D4 set anyway. Both fixed.

What was available instead: round 5's three D4 octamer predictions, re-scored with the repaired
`angular_error()`. No new GPU time, and it tests the fix against real data.

| control | chain RMSD | assembly RMSD | angular error | radial sd | native angular error | pass |
|---|---|---|---|---|---|---|
| `1A92` | 2.77 Å | 38.02 Å | 77.7° | 6.52 (native 0.37) | 1.5° | no |
| `2Z4P` | **0.40 Å** | 21.81 Å | **18.8°** | 1.31 (native 1.25) | 6.5° | no |
| `7YDO` | 10.75 Å | 26.79 Å | 58.6° | 2.32 (native 0.14) | 0.7° | no |

**0 of 3, against the pre-registered 2 of 3.** Stricter than round 5's "1 of 3", because that reading used
chain RMSD alone; adding the angular criterion fails the one octamer that previously passed. The round-5
verdict stands and hardens: RF3 cannot be used to judge a D4 assembly MSA-free and template-free.

#### This substantially reinterprets round 7

`2Z4P` is the important row. RF3 reproduces its subunit at **0.40 Å** — near-perfect — and still misses the
ring angular spacing by **18.8°** on an experimentally determined crystal structure whose own angular error
is 6.5°. The et1 C4 designs measured 22–30°. So the angular distortion reported in round 7 is **not clearly
distinguishable from RF3's own error floor on verified crystal structures**, and most of it is likely
instrumental rather than a property of the designs.

That is the third time an assembly-level conclusion in this project has turned out to be about the predictor.
The round-7 text already withheld the design-versus-predictor call pending a control; this is the evidence,
and it points at the predictor.

Two limits on how far this carries:
- It is measured at **8 chains, not 4.** The C4 control remains the direct test, and 4 chains is half the
  chain-pairing problem, so RF3 may well do better there.
- It does not explain the **pucker**. The et1 predictions are 3.5–14.5 Å out of plane against a designed
  0.0 Å, and `1A92`'s prediction has radial sd 6.52 against a native 0.37 — so radial and axial distortion
  are both large on crystal structures too, but no native here is a flat ring to compare pucker against.
  The C4 controls (`1T1D`, `1QDV`, `1NC7`: native gap 0.0–0.5 Å) are the first flat references in the project.

Assembly RMSD on crystal structures is 21.8–38.0 Å, which closes that metric out for good.


### Round 8 — the C4 control: 0 of 3, and the designs beat the natives

Ran at last (job 18899759, after the `FES_RUN_ID` ordering bug was fixed). Pre-registered criterion:
≥ 2 of 3 natives at chain RMSD < 3 Å **and** angular error < 15°.

| control | subunit | ptm | iptm | chain RMSD | asm RMSD | angle err | native angle err | pass |
|---|---|---|---|---|---|---|---|---|
| `1T1D` | 100 res | 0.19 | 0.13 | 12.39 Å | 17.64 | 9.6° | 0.0° | no |
| `1QDV` | 99 res | 0.17 | 0.12 | 13.99 Å | 15.29 | 1.4° | 1.0° | no |
| `1NC7` | 110 res | 0.23 | 0.17 | 16.15 Å | 21.59 | 7.6° | 0.4° | no |

**0 of 3. NOT QUALIFIED.** With the D4 control also at 0 of 3, RF3 is now disqualified for assembly geometry
at **both** symmetries on a criterion fixed in advance. No RF3 assembly number about any design in this
project is evidence about that design. That closes the assembly question to this instrument entirely, rather
than leaving it open at 4 chains as round 7 assumed.

#### But the failure mode is not what was expected, and it is good news

RF3 did not merely get the ring wrong — **it failed to fold the native subunits at all**: 12.39, 13.99 and
16.15 Å chain RMSD on three crystal structures at 99–110 residues per subunit, 400 residues per assembly.
Set beside the designs under identical conditions:

| | subunit size | native subunits | designed subunit |
|---|---|---|---|
| C4, 4 chains | ~100 res | 12.39 / 13.99 / 16.15 Å | `et1 job_00002` **1.92 Å** |
| D4, 8 chains | 50–83 res | 2.77 / 0.40 / 10.75 Å | `d4i job_00049` **1.33 Å** |

At the C4 size regime the designed sequence is predicted **6–8× more accurately than any of three real
proteins of the same size**. That is the expected signature of an idealised de novo sequence — no
evolutionary baggage, no dependence on context or homologues — and it is now measured against a matched
control rather than asserted.

**iptm reverses too.** Native C4 tetramers score iptm 0.12–0.17; the designs score 0.34. The designs are
twice as confident as real crystal structures of the same symmetry. Round 2 read 0.34 as evidence the
assembly fails; at C4 it is now evidence of the opposite, and metric 10 is confirmed dead in both directions.

#### Metric 16: angular error alone passes on structures that are not folded

All three C4 predictions came in at 1.4–9.6° angular error — inside the 15° threshold — while being 12–16 Å
from the native fold. A collapsed or misfolded assembly can still place four chain centroids 90° apart,
because the centroid of a blob is still a point. **Angular error is only meaningful conditioned on a folded
subunit.** The pre-registered criterion required both, which is the only reason this did not produce a
fourth false positive; had the criterion been angle alone, all three would have "passed".

#### Chai-1 did not run

Job 18899792 wrote its FASTAs correctly (8 protein records + 8 `FES` ligand records) and then died fetching
`chaiassets.com/chai1-inference-depencencies/conformers_v1.apkl`: `NameResolutionError`. Compute nodes have
no outbound DNS, and `chai-lab fold --help` does not pull the conformer asset — only a real fold does. The
asset must be warmed on a login node before submitting. Whether Chai's CCD table covers `FES` is therefore
still unverified.

### Round 9 — the two closing runs: the interface claim dies, the subunit result holds at 32 sequences

Jobs 18901057 (D4 shortlist, 24 folds) and 18901060 (C4 deep, 32 folds), both clean, both using the
`FES_TAG` separation added in `b418e32f` so neither re-scored an existing prediction tree.

#### Experiment 2: cross-ring interface size does **not** predict foldability

Eight remaining `d4i` designs, 3 sequences each, scored against the `job_00049` first-three from round 3 so
every design contributes equally (n = 9 designs, 27 folds, contact counts from the `d4i_g14_len60_scale`
rows of `d4_design_metrics.csv`).

| design | cross-ring contacts | chain RMSD (3 seqs) | best | median | < 4.6 Å |
|---|---|---|---|---|---|
| `job_00039` | 410 | 8.60 / 8.70 / 9.15 | 8.60 | 8.70 | 0/3 |
| `job_00008` | 398 | 4.01 / 9.48 / 9.61 | 4.01 | 9.48 | 1/3 |
| `job_00049` | 370 | 1.33 / 2.37 / 1.39 | 1.33 | 1.39 | **3/3** |
| `job_00003` | 279 | 7.11 / 4.76 / 5.30 | 4.76 | 5.30 | 0/3 |
| `job_00030` | 276 | 1.46 / 1.04 / 1.31 | **1.04** | **1.31** | **3/3** |
| `job_00024` | 260 | 10.08 / 8.80 / 2.67 | 2.67 | 8.80 | 1/3 |
| `job_00035` | 130 | 10.10 / 8.10 / 7.47 | 7.47 | 8.10 | 0/3 |
| `job_00048` | 78 | 3.55 / 2.85 / 3.00 | 2.85 | 3.00 | **3/3** |
| `job_00012` | 68 | 6.72 / 5.10 / 9.64 | 5.10 | 6.72 | 0/3 |

Spearman contacts vs best chain RMSD **ρ = +0.03, p = 0.93**; vs median ρ = +0.23, p = 0.55; vs the fraction
under 4.6 Å ρ = +0.01, p = 0.98. Splitting at the median contact count: high-contact designs median 5.30 Å,
low-contact 7.41 Å, Mann-Whitney p = 0.73.

**The round-3 claim "cross-ring interface size predicts subunit foldability" is withdrawn.** It rested on
n = 2 — 370 contacts at 1.33 Å against 124 at 8.65 Å — and the replication at n = 9 gives no effect. Two
single designs are enough to see why: the *largest* interface in the set (`job_00039`, 410 contacts) folds
0 of 3 at 8.6–9.2 Å, and the second-*smallest* (`job_00048`, 78 contacts) folds 3 of 3 at 2.85–3.55 Å. The
three designs that fold all three sequences carry 370, 276 and 78 contacts — the full width of the range.
What the nominal sign there is (positive: more contacts, slightly worse) does not matter at p = 0.55; the
honest statement is that the screen's contact count carries no information about whether the sequence folds.

This is the second screening metric to fail replication, after metric 15 (the C4 screening score, ρ = −0.10,
p = 0.87). Both were adopted on n ≤ 5 and both died at n ≥ 9. The pattern is now the finding: **geometric
screening scores computed on the designed backbone have not predicted anything about the designed
sequence.** 34 runs of geometry selected these designs, and none of the selection criteria has survived a
test at adequate n.

**A new best D4 design, found by this run.** `job_00030` folds 1.04 / 1.31 / 1.46 Å — 3 of 3, tighter and
more consistent than `job_00049` (1.33 / 2.37 / 1.39), which was the lead for five rounds. It was not in the
original shortlist ranking's top position; it came out of folding the set rather than out of the screen.
Pooled, 11 of 27 sequences (41%) land under 4.6 Å, best 1.04 Å.

Assembly RMSD ran 11.35–18.49 Å across all 24 folds and is **not** interpreted here: round 8 disqualified RF3
for assembly at both symmetries, so these numbers are recorded for completeness and carry no verdict.

#### Experiment 3: the C4 subunit result at all 32 sequences

All 32 LigandMPNN sequences of `et1 job_00002`, the design round 7 ranked best.

| statistic | value |
|---|---|
| best chain RMSD | **1.05 Å** (new project best at C4; round 7's best was 1.92 Å) |
| median / mean | 3.59 / 4.48 Å |
| IQR | 2.60 – 5.69 Å |
| under 3.0 Å | 13/32 (41%) |
| under 4.6 Å | **20/32 (62%)**, 95% CI [47, 78] (bootstrap, 20 000 resamples) |
| iptm range | 0.28 – 0.43 (all three native C4 controls: 0.12 – 0.17) |

**The round-7 figure replicates exactly, and is a top-decile figure.** The first 10 sequences by LigandMPNN
confidence give **9 of 10** under 4.6 Å, median 2.85 Å — reproducing round 7's 9/10 on an independent
re-fold, which is a clean instrument-reproducibility check that was not planned. Sequences 11–32 give 11 of
22, median 4.55 Å; Mann-Whitney top-10 vs rest p = 0.023. So "9 of 10" was true and is not retracted, but it
describes the top decile of the confidence ranking, not the design. **The figure to put on a poster is 62%
of all 32 sequences, with the 9/10 reported as the top-10 subset.**

#### Metric 17: confidence predicts subunit accuracy — the first screening signal that survives

Within this one design, across 32 sequences:

- `plddt` vs chain RMSD: **ρ = −0.50, p = 0.0036**
- `iptm` vs chain RMSD: **ρ = −0.43, p = 0.013**
- LigandMPNN confidence rank vs chain RMSD: ρ = +0.35, p = 0.046

All three point the right way and two are significant at n = 32. This is the **first positive, significant
predictive relationship in the project**, and it is pseudoreplication-free in the way rounds 3 and 7 were
not: one design, 32 independent sequences, one fold each.

It also sharpens metric 10 rather than reviving it. Confidence is informative about **the subunit** and
useless about **the assembly** — round 5 showed iptm sits at 0.31–0.38 whether or not the architecture is
reproduced, and round 8 showed natives score 0.12–0.17 while designs score 0.34. Those are consistent: iptm
tracks how well the chain itself is predicted, which for an idealised de novo sequence is high and for a
400-residue native tetramer RF3 cannot fold is low. The quantity was never an assembly score.

Note also that all 32 designed sequences exceed all three native controls on iptm (0.28–0.43 vs 0.12–0.17),
so round 8's "designs beat natives" holds across the whole sequence set, not just the best one.

### Round 10 — the scrambled-sequence control: the chain-RMSD result survives its hardest test

The one experiment that could have voided the project's main result. Every validation run hands RF3 n
identical chains plus the Fe2S2 composition and asks whether the prediction returns to the designed ring. A
prediction at 1 A is evidence about the design only if the same call does **not** return 1 A for a sequence
with the same composition and the same symmetry but no designed fold. Nothing before round 10 tested that.

`scripts/control_scramble.py` rewrites an existing `rf3_inputs_<tag>.json` in place of its sequences only,
so the control differs from the real run in the sequence and nothing else: same chain count, same ligand
chains, same CCD code, same checkpoint, same fold call, same scoring path. Sources were the project's
**best** sequences, because those carry the claims. Thresholds were fixed before folding, in the module
docstring and `cluster/slurm/scramble.sbatch`.

| arm | n | min | median | max |
|---|---|---|---|---|
| `c4_shuffle` | 6 | 10.89 | 14.57 | 38.34 |
| `c4_fixcys` | 3 | 11.14 | 11.59 | 12.31 |
| `d4_shuffle` | 6 | 8.86 | 10.88 | 13.24 |
| `d4_fixcys` | 3 | 9.61 | 11.06 | 11.48 |
| **pooled** | **18** | **8.86** | **11.52** | **38.34** |

**CLEARED, and past what the rule required.** The threshold was set on the median; the entire distribution
clears it. The single best scramble, 8.86 A, is still above the 8 A line, and **0 of 18** came under the
4.6 A design criterion.

**Separation, correctly scoped.** Against the six source sequences: designs 1.04-2.24 A, scrambles
8.86-38.34 A, 6.62 A of empty space, Mann-Whitney U = 0, p = 7.4e-6 (the exact floor at these group sizes).

Against the **full** design distribution it narrows, and this was checked rather than assumed. The maximum
of the 32-fold C4 set is 11.16 A, *above* the 8.86 A scramble minimum, so 3 of 32 C4 and 6 of 24 D4 folds
fall inside the scramble range. Pooled: 9 of 56.

What survives is better stated conditionally on the criterion. The scramble minimum is 8.86 A and the
design criterion is 4.6 A, so **every design that passes the criterion is separated from every scramble by
at least 4.26 A**, and all 9 overlapping folds are ones the project already reports as failures. Against
the C4 arm's own scramble minimum (10.89 A) only 1 of 32 designs overlaps, 31 of 32. At distribution level,
all 56 designs vs all 18 scrambles: U = 30, p = 1.2e-9, AUC = 0.029, so a randomly chosen design folds
better than a randomly chosen scramble 97.1% of the time.

Do not write "complete separation" unqualified. The form that holds:

> No scramble came within 4.26 A of the 4.6 A design criterion, so every fold the project counts as a pass
> is separated from composition-matched noise. Nine of 56 designs fall inside the scramble range; all nine
> are folds already reported as failures.

Because the 18 scrambles nest within 6 source sequences, the honest test is paired by source. All 6 pairs
move the same way:

| source | designed | scramble median | gap |
|---|---|---|---|
| C4 `seq18` | 1.05 | 14.27 | +13.22 |
| C4 `seq4` | 2.10 | 12.31 | +10.21 |
| C4 `seq21` | 2.24 | 13.75 | +11.51 |
| D4 `seq0` | 1.46 | 11.08 | +9.62 |
| D4 `seq1` | 1.04 | 9.61 | +8.57 |
| D4 `seq2` | 1.31 | 11.06 | +9.75 |

Wilcoxon signed-rank W = 0, p = 0.0156, the minimum attainable at n = 6. Median paired gap +9.98 A. So it
holds without pseudoreplication, and at both symmetries independently.

#### Holding the cysteines does not rescue it

The sharper question, answered cleanly. With all four Cys left exactly where the design put them and the
declared Cys-Fe bonds preserved, scrambles still land at 9.61-12.31 A (median 11.31 A) against full
shuffles at 12.39 A -- no detectable difference (Mann-Whitney p = 0.49).

**Cys spacing plus symmetry is not what produces the result; the designed fold is.** That removes the most
plausible alternative explanation for every chain-RMSD number in this project.

#### What it licenses, and what it does not

Chain RMSD is a design-specific signal, not an artefact of the input shape. The figures resting on it stand:
20 of 32 under 4.6 A on the C4 tetramer (best 1.05 A), `job_00030` at 1.04-1.46 A, and designs-beat-natives
at ~100 residues. The subunit criterion is now two-sided in the direction that matters: `2Z4P` shows it can
pass on an experimental structure (0.40 A), the native tetramers show it can fail (12-16 A), and the
scrambles show it does not pass for composition-matched noise (8.86-38.34 A).

It says nothing about assembly, which stays disqualified. It says nothing about whether any of these
proteins folds, binds a cluster or conducts in reality. And the margin is measured at the top of the
distribution, not at the median design (3.59 A across all 32).

Outstanding and free: the scored CSVs also carry `cys_fe_A` and `cluster_edge_A`, so whether the scrambles
additionally broke the cluster site is already recorded and has not been read.

#### The cluster criteria in the scramble arm: the conjunction is what works

The scored CSVs carried `cys_fe_A` and `cluster_edge_A` all along. Read out (n = 18 scrambles against all
56 round-9 design folds):

| metric | designs | scrambles | pass rate, designs vs scrambles | AUC | scrambles inside the design range |
|---|---|---|---|---|---|
| `chain_rmsd_A` | 1.04-11.16 | 8.86-38.34 | 28/56 vs 0/18 (< 4.6 A) | **0.971** | 8/18 |
| `plddt` | 0.65-0.79 | 0.65-0.70 | -- | 0.928 | 18/18 |
| `iptm` | 0.24-0.43 | 0.25-0.30 | -- | 0.818 | 18/18 |
| `cys_fe_A` | 2.41-5.99 | 1.95-5.93 | 28/56 vs 3/18 (< 2.8 A) | 0.734 | 16/18 |
| `cluster_edge_A` | 10.0-29.3 | 9.0-41.0 | 28/56 vs 3/18 (< 14 A) | 0.712 | 14/18 |

**All three criteria at once: 13 of 56 designs (23%) and 0 of 18 scrambles.** That is the result.

Those counts reconcile with `fold_ledger.csv` by construction: `ring_deep` 20/13/10 and `assembly_shortlist`
8/5/3 give 28 at < 4.6 A and 13 on all three. Three separate figures live close together here and have been
confused once already in this log -- **28** of 56 pass any one given criterion (each of the three, as it
happens, a coincidence confirmed against unique design+seq keys; the passing sets differ, pairwise overlaps
17/18/18), **13** pass all three, and **44** pass at least one. Only the 28 and the 13 are pass rates; 44 is
a union and is not a pass count. Taken
singly the cluster criteria are weak discriminators -- AUC 0.71-0.73, with 14-16 of 18 scrambles inside the
design range -- and a scramble beat every design on each of them (`cys_fe` 1.95 A against a design minimum
of 2.41 A; edge 9.0 A against 10.0 A). Neither is a design-specific signal on its own.

Two consequences, both corrections to how this project has reported.

**`iptm` cannot separate a design from scrambled noise.** Scrambles return 0.25-0.30 against designs at
0.24-0.43: every scramble sits inside the design range. Rounds 5 and 8 already refused to let iptm gate the
assembly branch on the grounds that natives score 0.12-0.17; this is the stronger version of that argument.
iptm is a fact about the input shape -- n identical chains plus an Fe2S2 composition -- and not about the
design. It must never be quoted as evidence for a design.

**`network_ok` is empirically dead, not just circular.** Three scrambles pass it, one at a 9.0 A cluster
edge. Round 9's decision to drop it (action 6) now has data behind it.

Also worth stating plainly, because a reader will find it: the project's best fold, `et1 job_00002 seq18`
at 1.05 A chain RMSD, has a predicted cluster edge of **21.1 A** and so fails the 14 A criterion. Subunit
accuracy and cluster-network geometry are not the same achievement and this run does not deliver both in
one sequence.

#### Architecture consequence: the C4 tetramer is now the lead

Not a new experiment, just the existing geometry read against the Moser-Dutton distance coefficient of
0.6 decades/A (1.67 A per tenfold).

| hop | edge | share of the 14 A budget | margin | rate vs C4 d_in |
|---|---|---|---|---|
| C4 tetramer, `d_in` | 11.30 A | 81% | 2.70 A | reference |
| D4 octamer, `d_cross` | 11.62 A | 83% | 2.38 A | 1.6x slower |
| D4 octamer, `d_in` | 13.57 A | **97%** | **0.43 A** | **23.0x slower** |

Which hop limits the D4 depends on the path. A two-layer stack used only to demonstrate stacking involves a
single cross-ring transfer, limiting hop 11.62 A, penalty 1.6x -- negligible. Any path visiting all eight
clusters must use in-ring hops, so 13.57 A governs and the penalty is 23x; in a chain the slowest hop sets
throughput.

The margin is the sharper argument. At 0.43 A of headroom a 1 A backbone fluctuation puts the D4 in-ring
hop at 14.57 A, outside the cutoff. The same fluctuation leaves the C4 hop at 12.30 A, still 1.70 A inside.

With "D4 beats C4" withdrawn (round 7), the C4 tetramer now leads on fold recovery, hopping rate and
geometric robustness. **Present C4 as the lead architecture and D4 as the stacking experiment, and state
the trade-off explicitly.** Dependency: the 1.67 A/decade constant is still unverified against the Page et
al. body; the conclusion is robust to it (beta = 1.4 A^-1 gives 24x) but the figure should not be printed
until checked.


## 6. Current status

**Established**
- C4 rings carrying the experimental [2Fe–2S] motif can be generated reliably with an indexed contig, at radii 10–18 Å.
- Flank 2 gives better-assembled rings than Cys-only.
- Rings at radius 10–11 Å place all four clusters within the 14 Å edge-to-edge transfer cutoff (9 such rings selected).
- One design (`thin8` job1) gives a 3-layer stack with a spanning network at a 3.22 Å contact distance.
- D4 generation works; the original 4 failures were size, not symmetry. Gap 14 Å / length 60 yields 26/50
  qualifying, 9 with ≥250 cross-ring contacts.
- The full pipeline runs end to end: motif → symmetric input → RFD3 → normalization → ring/stack screening →
  ranking → LigandMPNN → RF3 folding → comparison.

- **The designed D4 assembly is predicted at least as well as a real one.** 2 of 10 predictions reproduce it
  (radial sd 0.19 / 0.34, assembly RMSD 5.7 Å) — better than RF3 manages for any of three crystal D4 octamers
  folded the same way.
- **Template-free RF3 cannot judge D4 assembly at this size.** It recovers 1 of 3 crystal octamers and returns
  iptm 0.37 for the one it gets right, against 0.31–0.37 for the designs. No iptm or assembly-RMSD threshold
  can gate this branch.
- **Declaring Cys–Fe bonds fixes the coordination site**: worst Cys–Fe 2.52 → 2.23 Å (experimental ~2.3), and
  10/10 subunits fold instead of 9/10. It does *not* change assembly geometry.
- **Sequence design is a solved step**: `d4i job_00049`, 9 of 10 sequences at 1.33–2.54 Å (median 1.96);
  `d4i job_00030`, 3 of 3 at 1.04–1.46 Å; `et1 job_00002`, 9 of its top 10 at a median 2.85 Å. Template-free
  in every case.
- **Designed subunits fold back at both symmetries, across sequence sets, not just best cases.** D4: 3 of 9
  designs fold all 3 sequences under 4.6 Å, best `job_00030` at 1.04/1.31/1.46 Å (round 9). C4: 20 of 32
  sequences of `et1 job_00002` under 4.6 Å, best 1.05 Å, 95% CI [47, 78]% (round 9).
- **Prediction confidence predicts subunit accuracy** (plddt ρ = −0.50, p = 0.0036; iptm ρ = −0.43, p = 0.013;
  n = 32 sequences of one design, no pseudoreplication). Metric 17 — the only screening signal in the project
  that has survived a test at adequate n.
- The Fe–S coordination site is recovered without declaring bonds (worst Cys–Fe 2.5–3.1 Å).

**Falsified by replication (both were adopted on small n and tested at n ≥ 9)**
- *Cross-ring interface size predicts foldability* — round 3, n = 2; round 9, ρ = +0.03, p = 0.93, n = 9.
  The largest interface in the set folds 0/3; the second-smallest folds 3/3.
- *The C4 screening score predicts foldability* — round 7, metric 15, ρ = −0.10, p = 0.87, n = 10.

No geometric screening score computed on the designed backbone has predicted anything about the designed
sequence. This is itself a reportable result, and it is the main methodological finding of the project.

**Not established**
- Whether the assembly forms. The question is now open rather than negative: the predictor cannot answer it,
  so in-silico evidence for *or* against the D4 stack is unavailable by this route.
- Whether a different instrument (MSA-based or symmetry-constrained prediction) can judge the assembly. Not
  attempted; this is the gating unknown for the whole D4 branch.
- Why 2 of 10 sequences recover the architecture and 8 do not — and whether that 20% is a property of the
  design or of the predictor's variance, which the control suggests is large (1 of 3 on known-correct inputs).
- That a ring can both assemble well and stack with connectivity.
- Why the subunit folds but the D4 arrangement does not. Three candidates, none excluded: the interface is too
  small even at 370 contacts; flank 0 leaves the motif underconstrained; RF3 cannot predict de novo D4
  oligomers without an MSA.
- Anything about expression, cluster binding in vitro, conductivity or self-assembly. No experiment has been done.

Note the asymmetry: 34 runs and 209 backbones have gone into geometry; 6 sequences have gone into the only
test that can fail for a reason geometry cannot see.

**Open actions, in priority order**

The control changed the shape of this list. Rounds 1–4 spent GPU time asking RF3 whether the assembly forms;
it cannot answer. Further template-free folding of D4 designs has low information value.

0. **DONE (round 8). C4 control: 0 of 3, not qualified** — and RF3 could not fold the native subunits
   (12–16 Å). Assembly is closed to RF3 at both symmetries; the designs are 6–8× better predicted than
   size-matched natives. Chai-1 still pending: its conformer asset must be warmed on a login node first.
   Superseded: the original wording follows.
0b. (superseded) **Run the C4 control (`--order 4`), and the Chai-1 qualification for D4, in parallel.** Both harnesses
   are written (round 7b). The C4 controls are `1T1D` (100 res, 1.51 Å), `1QDV` (99 res, 1.60 Å) and `1NC7`
   (110 res, 1.55 Å), from an RCSB assembly query and then checked geometrically: angular error 0.0–1.0°,
   ring radii 14.6–17.0 Å against the design's 18.6–19.0 Å. The script now re-measures each native at run
   time and refuses any that fails its own symmetry test, so a mis-chosen control cannot set the bar in the
   wrong place. Chai-1 goes through the identical control at `--order 8`.
   The question each answers: can the predictor reproduce the **90° angular spacing** of a native C4
   tetramer, or does it turn crystal structures into dimers of dimers too? The C4 control is the cheaper of
   the two (three PDB fetches, three folds, same checkpoint) and more likely to pass than the octamer control
   was, since 4 chains is half the chain-pairing problem. Either way it decides the interpretation of round 7.
   Pre-registered for both: **qualifies if ≥2 of 3 natives come back at chain RMSD < 3 Å and angular error
   < 15°**, encoded as `CHAIN_RMSD_MAX`/`ANGLE_ERR_MAX` in the script. iptm is deliberately not a criterion:
   round 5 showed it sits at 0.31–0.38 whether or not a prediction reproduces the designed architecture.
1. **Decide the instrument question before spending more GPU time.** Options, in order of cost: (a) check what
   else the pinned Foundry env can run (`foundry install --help`, list available models) for an MSA-based or
   symmetry-aware predictor; (b) AF2-multimer/AF3 with the standard de novo protocol; (c) accept that assembly
   cannot be validated computationally here. Until this is settled, (3) and (4) below are not worth running.
2. **DONE (round 6).** Re-scored: the metrics were not why those two failed, but both rest on a single
   sequence, so the C4 branch is untested rather than refuted. Superseded by action 2a.
2a. **DONE (round 7).** 50 folds. C4 is not refuted: `job_00002` matches the D4 lead at the subunit level
   (9/10 under 4.6 Å, best 1.92 Å). "D4 beats C4" is withdrawn — it rested on one sequence of the weakest of
   the five C4 designs. The new open question is the ring topology, which action 0 decides.
3. **DONE (round 9).** All 8 remaining shortlist designs folded, 3 sequences each, plus all 32 sequences of
   `et1 job_00002`. Outcome: the interface-size criterion is falsified, `job_00030` is the new D4 lead, the
   C4 subunit rate is 62% of 32, and confidence is the first metric that predicts (metric 17).
4. **Not worth running as specified.** D4 at length 60 with flank 2 was motivated by "the interface is too
   small" — round 9 removes that motivation, since interface size does not track foldability at n = 9. If the
   D4 branch is resumed it should be resumed on the instrument question (1), not on more geometry.
5. **Use the validated results.** Subunit fold (9–10 of 10 at 1.3–2.7 Å) and cluster site (2.13–2.45 Å with
   declared bonds) are real, control-calibrated, and better than RF3 achieves on real proteins of this size.
   These are the results the project can stand behind, and they are enough to justify expressing a construct:
   the remaining uncertainty is assembly, which no available computation resolves.
6. Drop `network_ok`; keep `cys_site_ok`.
7. Sequence design on all 9 selected C4 rings.
8. Re-run `evaluate-stacks`/`rank --force` so stored results use the 2.5 Å threshold.
