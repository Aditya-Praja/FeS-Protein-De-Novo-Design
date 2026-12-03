# P2b - the same test on a real protein. Crystal structure grey, its prediction
# over it. Label: 12.4 A. 1T1D, 100 residues per subunit, size-matched to
# et1 job_00002 - which is the whole point of the pair.
# Identical recipe to P2a: same zoom buffer (4), same orient target (the grey
# reference), same colours, same output size. Any difference between the two
# panels would read as an argument neither run makes.
reinitialize
@figures/common.pml

load runs/control_natives/1T1D.cif, native
load runs/control_native_d4/predictions_control/1T1D_native/1T1D_native_model.cif, pred
remove solvent
remove hydrogens

# Native chains are A, A-2, A-3, A-4 (symmetry copies); prediction chains A-D.
create native_A, native and chain A and polymer
create pred_A,   pred   and chain A and polymer
delete native
delete pred

align pred_A and name CA, native_A and name CA, cycles=0

hide everything
show cartoon, native_A or pred_A
color design_grey, native_A
color pred_accent, pred_A

orient native_A
zoom native_A, 4
hide labels

shoot figures/out/P2b_native_vs_prediction.png
