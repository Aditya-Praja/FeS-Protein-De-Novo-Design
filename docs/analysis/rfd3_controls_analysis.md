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
| `c4_pilot` | C4 | 18 | 100 | 0 | unindex | 1 | 16 | 7 | 5.48 | 8 | n/a | 0 | 0/1 | 0/1 |
| `c4_production` | C4 | 18 | 100 | 0 | unindex | 10 | 16 | 7 | 3.755 | 4 | n/a | 0.01 | 0/10 | 0/10 |
| `c4_flank2_test` | C4 | 18 | 100 | 2 | unindex | 10 | 57 | 21 | 4.195 | 96 | 0.345 | 0.03 | 0/10 | 0/10 |
| `ctrl1_mono_f2` | monomer | – | 100 | 2 | unindex | 5 | 0 | 0 | 0.3 | 2 | 0.94 | 0.01 | 4/5 | 0/5 |
| `ctrl2_mono_f0` | monomer | – | 100 | 0 | unindex | 5 | 0 | 0 | 0.66 | 0 | n/a | 0.01 | 5/5 | 4/5 |
| `ctrl3_r25_f2` | C4 | 25 | 100 | 2 | unindex | 5 | 64 | 20 | 7.01 | 96 | 0.31 | 0.04 | 0/5 | 0/5 |
| `ctrl4_r25_f0` | C4 | 25 | 100 | 0 | unindex | 5 | 16 | 6 | 4.7 | 0 | n/a | 0.01 | 0/5 | 0/5 |
| `ctrl5_len150_f2` | C4 | 18 | 150 | 2 | unindex | 5 | 61 | 23 | 4.79 | 112 | 0.25 | 0.03 | 0/5 | 0/5 |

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

1. **The motif can be inserted without symmetry.** Both monomer controls pass: `ctrl2_mono_f0` is 5/5 usable and
   4/5 clean (insertion RMSD 0.58–0.72 Å, 0 conjoined), and `ctrl1_mono_f2` is 4/5 usable with insertion RMSD
   0.29–0.41 Å and the 13-residue fragment threaded almost intact (contiguity 0.94–1.0). The one unusable
   `ctrl1` design (job_00003) has a single conjoined residue. `ctrl1` has 0/5 "clean" only because it has 1–6 minor clashes.
2. **Every C4 run fails, whatever was varied.** Across 36 C4 designs in 6 runs, none is usable (all have conjoined
   residues and insertion RMSD of 2.6 Å or more). Ring radius (18 vs 25 Å), chain length (100 vs 150) and flank
   (0 vs 2) change the numbers but never reach 0 conjoined.
3. **Flank 2 under C4 is worse than flank 0.** Conjoined residues rise from 12–16 (about 4 Cys × 4 copies, so every
   Cys) to 40–72, and clashes from 0–20 to 81–131. Contiguity drops to 0.06–0.44, so the native fragment is
   scattered along the chain. In flank-2 design 0, residues 38–50 land at chain positions 62, 64, 29, 65, 26, 27, 28,
   74, 77, 60, 57, 56, 55, and each chain has 21 peptide breaks (monomer: 0).
4. **A bigger ring or longer chains do not help.** Radius 25 gives insertion RMSD up to 8.5 Å at flank 2. Length 150 changes
   nothing material. The input geometry is not the cause: the fixed fragments of neighbouring copies stay at least
   12.9 Å apart at radius 18 Å.
5. **Conclusion (working, not proven).** The failure follows the symmetric C4 setup with unindexed motif residues.
   RFD3 places the fixed residues in the right place in space but in the wrong order along each chain, so the
   backbone is not threaded through them. I did not identify the cause inside RFD3.
6. **The normalizer's rejections are correct.** `process-rfd` rejected all of `c4_production` (10 of 10 discovered),
   `c4_flank2_test` (10/10) and `c4_pilot` (2/2) for "Ambiguous conjoined motif residues".

