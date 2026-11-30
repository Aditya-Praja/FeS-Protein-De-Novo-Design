# Fe–S wire design: debugging log, experiments and status

State of the repository as of commit `09be0920`. 127 RFdiffusion3 backbones across 25 productive runs;
4 further runs (D4) failed to produce output. Everything below is backbone/assembly **geometry** except the
final validation section. Regenerate the tables with the scripts named in each section.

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

### F. D4 (two rings, designed interface) — failed
`d4a_g14_r11`, `d4b_g15_r11`, `d4c_g13_r10`, `d4d_g20_r11_control`: all 4 runs, `status: failed, returncode 1`,
including the wide-gap control. Inputs pass RFD3's own D4 symmetry check and the frame convention matches
`rfd3.inference.symmetry.frames.get_dihedral_frames` exactly (unit-tested). **Cause unknown — the Slurm `.err`
files have not been read.**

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
| **2. D4** (designed inter-ring interface) | **Blocked.** All 4 runs failed, cause unknown | §3F |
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

### First validation result (n = 1 sequence, 1 design — `et1_r10_o` job0, best sequence)
| plddt | ptm | iptm | ring RMSD | chain RMSD | worst Cys–Fe | cluster edge | network | Cys site |
|---|---|---|---|---|---|---|---|---|
| 0.71 | 0.27 | 0.26 | 16.8 Å | 5.5 Å | 4.6 Å | 20.4 Å | no | no |

**This design does not fold back to its ring.** `iptm` 0.26 means RFD3's predictor has essentially no
confidence in the four-chain arrangement; the ring RMSD of 16.8 Å and chain RMSD of 5.5 Å agree; the
coordinating site (4.6 Å vs ~2.3 Å experimentally) and the cluster network (20.4 Å vs ≤14 Å) are not recovered.

Caveats: one sequence of one design out of 32 per design and 9 selected rings; no MSA (standard for de novo
designs, but worth noting); and the prediction had to place four Fe₂S₂ clusters unaided (`--bond-cys` declares
the coordination instead). It is a single negative data point, not a verdict on the branch.

---

## 6. Current status

**Established**
- C4 rings carrying the experimental [2Fe–2S] motif can be generated reliably with an indexed contig, at radii 10–18 Å.
- Flank 2 gives better-assembled rings than Cys-only.
- Rings at radius 10–11 Å place all four clusters within the 14 Å edge-to-edge transfer cutoff (9 such rings selected).
- One design (`thin8` job1) gives a 3-layer stack with a spanning network at a 3.22 Å contact distance.
- The full pipeline runs end to end: motif → symmetric input → RFD3 → normalization → ring/stack screening →
  ranking → LigandMPNN → RF3 folding → comparison.

**Not established**
- That any design folds. The one sequence tested does not.
- That a ring can both assemble well and stack with connectivity.
- Whether RFD3 can do D4 at all with this input.
- Anything about expression, cluster binding in vitro, conductivity or self-assembly. No experiment has been done.

**Open actions, in priority order**
1. Sequence design on all 9 selected rings, then fold the top sequences. One negative result is not a decision;
   a pass rate over ~300 sequences is.
2. If nothing folds: the rings are geometrically valid but not designable, and the question becomes whether the
   motif placement (radius 10–11 Å is tight) is compatible with a foldable 100-residue subunit.
3. Read a D4 `.err` file and either fix or abandon branch 2.
4. Scale `thin8` settings to 50–100 designs under the 2.5 Å screen with a neighbour-contact requirement.
5. Re-run `evaluate-stacks`/`rank --force` on earlier runs so stored results use the 2.5 Å threshold.
