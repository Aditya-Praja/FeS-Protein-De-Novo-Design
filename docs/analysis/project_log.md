# Fe–S wire design: debugging log, experiments and status

State of the repository as of commit `859b95a1` (2026-12-02). 209 RFdiffusion3 backbones across 34 runs.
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

---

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

**Not established**
- That any design folds. Both sequences tested do not.
- That a ring can both assemble well and stack with connectivity.
- Whether D4 at a useful subunit size (60+ residues, flank 2) folds. Only the 40-residue probe has been folded.
- Anything about expression, cluster binding in vitro, conductivity or self-assembly. No experiment has been done.

Note the asymmetry: 34 runs and 209 backbones have gone into geometry; 2 sequences have gone into the only
test that can fail for a reason geometry cannot see.

**Open actions, in priority order**
1. LigandMPNN on the corrected `d4i` shortlist (inputs already at `runs/d4i_g14_len60_scale/ligandmpnn_dihedral_inputs`).
   Watch `confidence` / `ligand_interface_confidence` against the probe's 0.93 / 0.91.
2. Fold the two *extremes* of that shortlist first, not the top 10: `job_00039` (410 cross-ring contacts) and
   `job_00048` (78). If both land near iptm 0.35, interface size is not the limiting variable and the problem is
   D4 itself; if only `job_00039` moves, interface size is the handle and the rest is worth the GPU time.
3. At the gate, check predicted cluster **radial spread** explicitly alongside plddt/ptm/iptm/RMSD — the probe
   passed `network_ok` with its symmetry destroyed.
4. Sequence design on all 9 selected rings, then fold the top sequences. One negative result is not a decision;
   a pass rate over ~300 sequences is.
5. Decide the fallback in advance: if D4 stays near iptm 0.35 regardless of interface size, the move is a C4 ring
   with a thicker subunit, not more D4 sampling.
6. Scale `thin8` settings to 50–100 designs under the 2.5 Å screen with a neighbour-contact requirement.
7. Re-run `evaluate-stacks`/`rank --force` on earlier runs so stored results use the 2.5 Å threshold.
8. Read a D4 `.err` file to confirm the size diagnosis directly rather than by inference.
