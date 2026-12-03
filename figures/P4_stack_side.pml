# P4 - the designed octamer, perpendicular to the stack axis.
# TARGET ARCHITECTURE. The subunit is verified (job_00030 folds 3 of 3 at
# 1.04-1.46 A); the assembly is NOT - RF3 failed its control at both
# symmetries, so no prediction here is evidence about the stack.
# Never caption this panel as a predicted structure.
#
# Design: d4i_g14_len60_scale job_00030, the 14 A-gap 60-residue scale-up,
# 276 cross-ring contacts - mid-range for the set, and the new D4 lead.
reinitialize
@figures/common.pml

load runs/d4i_g14_len60_scale/rfd_outputs/job_00030/job_00030_d4i_g14_len60_scale_0_model_0.cif.gz, design
remove solvent
remove hydrogens

# Upper ring = chains A C E G (mean CA z = +10.81), lower = B D F H (-10.81).
# Their clusters are a c e g (z = +7.01) and b d f h (-7.01).
hide everything
show cartoon, design and polymer
color design_grey, design and chain A+C+E+G
color ghost_grey,  design and chain B+D+F+H

show spheres, design and resn FES
fes_colour design

python
edge("design", "a", "d", "cross_ring")   # 11.62 A - the cross-ring transfer step
edge("design", "a", "c", "in_ring")      # 13.57 A - within the upper ring
python end

# Layer gap: centroid of each ring's four clusters. Both sit on the symmetry
# axis, so this measures the 14.0 A plane separation and nothing else.
pseudoatom ring1_mid, selection=(design and chain a+c+e+g and resn FES)
pseudoatom ring2_mid, selection=(design and chain b+d+f+h and resn FES)
distance layer_gap, ring1_mid, ring2_mid
set dash_color, black, layer_gap
hide everything, ring1_mid or ring2_mid

# The stack axis is the SMALLEST-variance axis (the assembly is wider than it is
# tall), so orient leaves it pointing at the camera; turn it up to vertical.
orient design and polymer
turn x, 90
zoom design, 4
hide labels

shoot figures/out/P4_stack_side.png
