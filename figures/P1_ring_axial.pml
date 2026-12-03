# P1 - the designed ring, down the 4-fold axis.
# RFdiffusion3 backbone, BEFORE sequence design. Method, not result.
# Design: et1_r10_o job_00002 - the 10 A-radius ring at the rotated cluster
# orientation, the one whose 32 sequences were folded in round 9.
reinitialize
@figures/common.pml

load runs/et1_r10_o/rfd_outputs/job_00002/job_00002_et1_r10_o_0_model_0.cif.gz, design
remove solvent
remove hydrogens

# Protein chains are A-D (upper case); the four FES clusters are chains a-d.
hide everything
show cartoon, design and polymer
color ghost_grey,  design and polymer
color design_grey, design and chain A
set cartoon_transparency, 0.45, design and chain B+C+D

show spheres, design and resn FES
fes_colour design

# The four in-ring edges. All four come out at 11.30 A: this is one subunit
# placed four times by the C4 operator, so the edges cannot differ.
python
edge("design", "a", "b", "edge_ab")
edge("design", "b", "c", "edge_bc")
edge("design", "c", "d", "edge_cd")
edge("design", "d", "a", "edge_da")
python end

# The four cluster centroids are coplanar (z spread 0.00 A), so the smallest
# principal axis IS the 4-fold axis, and orient leaves it down the camera axis.
orient design and polymer
zoom design, 4
hide labels

shoot figures/out/P1_ring_axial.png
