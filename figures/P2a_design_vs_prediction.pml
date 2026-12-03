# P2a - one designed subunit, grey, with its MSA-free prediction over it.
# Label: 1.05 A. Source: docs/analysis/et1_r10_o_ring_deep_validation.csv,
# best of 32 sequences (seq18). Template-free and MSA-free: the predictor
# never saw this backbone.
reinitialize
@figures/common.pml

load runs/et1_r10_o/rfd_outputs/job_00002/job_00002_et1_r10_o_0_model_0.cif.gz, design
load runs/et1_r10_o/validation/predictions_ring_deep/9b3776015df9_job_00002_job_00002_et1_r10_o_0_model_0__seq18/9b3776015df9_job_00002_job_00002_et1_r10_o_0_model_0__seq18_model.cif, pred
remove solvent
remove hydrogens

create design_A, design and chain A and polymer
create pred_A,   pred   and chain A and polymer
delete design
delete pred

# cycles=0 disables outlier rejection, so the printed number is the straight
# all-CA RMSD over the subunit. Caption the 1.05 A from the CSV, not this one:
# the project metric is permutation-aware across chains and PyMOL's is not.
align pred_A and name CA, design_A and name CA, cycles=0

hide everything
show cartoon, design_A or pred_A
color design_grey, design_A
color pred_accent, pred_A

orient design_A
zoom design_A, 4
hide labels

shoot figures/out/P2a_design_vs_prediction.png
