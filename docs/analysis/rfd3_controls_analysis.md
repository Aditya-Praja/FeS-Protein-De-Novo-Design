# RFD3 control experiments: analysis

Based on the repository at commit `a72a8783` (all `rfd_outputs` present). Regenerate with:

```bash
python scripts/analyze_rfd3_runs.py c4_pilot c4_production c4_flank2_test \
    ctrl1_mono_f2 ctrl2_mono_f0 ctrl3_r25_f2 ctrl4_r25_f0 ctrl5_len150_f2
```

Files written: `docs/analysis/rfd3_run_summary.md` (table below) and `docs/analysis/rfd3_design_metrics.csv`
(one row per design).

## Summary table

| run | symmetry | radius (Å) | length | flank | placement | n | conjoined (median) | peptide breaks / chain | insertion RMSD (Å) | clashes | contiguity | motif RMSD (Å) | usable | clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `c4_production` | C4 | 18 | 100 | 0 | unindex | 10 | 16 | 7 | 3.755 | 4 | n/a | 0.01 | 0/10 | 0/10 |
| `c4_flank2_test` | C4 | 18 | 100 | 2 | unindex | 10 | 57 | 21 | 4.195 | 96 | 0.345 | 0.03 | 0/10 | 0/10 |
| `ctrl1_mono_f2` | monomer | – | 100 | 2 | unindex | 5 | 0 | 0 | 0.3 | 2 | 0.94 | 0.01 | 4/5 | 0/5 |
| `ctrl2_mono_f0` | monomer | – | 100 | 0 | unindex | 5 | 0 | 0 | 0.66 | 0 | n/a | 0.01 | 5/5 | 4/5 |
| `idx1_mono_f2` | monomer | – | 100 | 2 | contig | 5 | n/a | 0 | n/a | 0 | 1 | 0.01 | 5/5 | 4/5 |
| `idx2_mono_f0` | monomer | – | 100 | 0 | contig | 5 | n/a | 0 | n/a | 0 | n/a | 0.01 | 5/5 | 3/5 |
| `idx3_c4_f2` | C4 | 18 | 100 | 2 | contig | 5 | n/a | 0 | n/a | 0 | 1 | 0.03 | 5/5 | 3/5 |
| `idx4_c4_f0` | C4 | 18 | 100 | 0 | contig | 5 | n/a | 0 | n/a | 4 | n/a | 0.01 | 5/5 | 2/5 |

Column definitions:

- **placement**: `unindex` (RFD3 chooses where the fixed fragments go) or `contig` (fragments fixed at set chain positions with native gaps).
- **conjoined**: RFD3 `n_conjoined_residues`. Number of fixed motif residues whose atoms matched more than one generated residue. Median over designs. RFD3 only reports it for `unindex` runs, so it is blank for `contig` runs.
- **peptide breaks / chain**: peptide bonds with C(i)-N(i+1) > 1.8 Å, measured directly on the output structure (median).
- **insertion RMSD**: RFD3 `insertion_rmsd`; how far the generated backbone sits from the fixed motif. Blank for `contig` runs.
- **clashes**: RFD3 inter-residue side-chain plus backbone clashes (median).
- **contiguity**: for flank runs, the fraction of native neighbouring fixed residues (i, i+1) that sit at consecutive chain positions in the output (1.0 = fragment threaded intact). Not defined for flank 0.
- **motif RMSD**: CA RMSD of the fixed residues after rigid superposition onto the output. It is near 0 for every run because the fixed atoms are written back unchanged, so it confirms the motif is intact but does not discriminate between runs.
- **usable**: every fixed residue is found in the output, at most 1 peptide break per chain, and (where RFD3 reports them) 0 conjoined residues, insertion RMSD < 1.5 Å and contiguity >= 0.9. **clean**: usable and zero clashes.

Sample sizes are small (5 or 10 designs per run, 1 for `c4_pilot`), so read the counts as directional.

## Findings

1. **Unindexed motifs fail under C4; indexed ones work.** All 36 C4 designs placed with `unindex` are unusable
   (conjoined residues, scrambled fragments, many peptide breaks). With an indexed contig (`contig`), all 5 designs of
   both C4 runs are usable: `idx3_c4_f2` has 0 peptide breaks, contiguity 1.0 and all fixed residues mapped;
   `idx4_c4_f0` has 0 breaks (one design has 1) and all fixed residues mapped. Only the placement mode changed.
2. **The monomer controls agree.** `unindex` works without symmetry (ctrl1/ctrl2) and `contig` works without
   symmetry (idx1/idx2: 5/5 usable). So the failure was specific to unindexed motifs combined with C4.
3. **Radius, chain length and flank were not the cause.** Radius 25 Å and length 150 did not help the `unindex` runs.
4. **Clean counts** (usable and zero clashes): idx1 4/5, idx2 3/5, idx3 3/5, idx4 2/5. The remaining
   designs have 1-4 clashes, most likely small side-chain overlaps.
5. **Limits of this judgement.** For `contig` runs RFD3 does not report conjoined residues or insertion RMSD, so
   "usable" rests on my structure checks (all fixed residues found, breaks <= 1 per chain, contiguity >= 0.9).
   The fixed atoms are written back unchanged, so motif RMSD (0.01-0.03 Å) does not discriminate. These runs
   do not show that the rings are symmetric, that neighbouring chains form a sensible interface, or that the
   sequences would fold or bind a cluster.

Caveats: 5 designs per run is a small sample. `c4_pilot`'s processed stage still says "discovered 2" because it was
run before the `.cif`/`.cif.gz` duplicate fix. `c4_production` has only 10 of its 100 jobs run.

## Suggested next steps

1. Run `process-rfd` on `idx3_c4_f2` and `idx4_c4_f0`. It may reject them with "Missing explicit RFD3
   diffused_index_map" if RFD3 does not write that map for contig-placed motifs; if so, derive the map from the
   `sampled_contig` stored in each design's metadata.
2. Run `evaluate-rings`, `evaluate-stacks`, `rank` and `prepare-mpnn` on the surviving designs to check ring
   symmetry, interface contacts and stacking.
3. Choose flank 2 or Cys-only. `idx3_c4_f2` has the better clean rate (3/5 vs 2/5), but 5 designs cannot separate them.
4. Generate a larger batch (for example 50-100) with the better setting before sequence design.
