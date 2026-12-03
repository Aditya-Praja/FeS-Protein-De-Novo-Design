# P3 - one [2Fe-2S] cluster and the four cysteines that hold it.
#
# SUBSTITUTION, read before captioning: there is no declared-bond run on the
# 10 A C4 ring. The only bonded run in the repo is the D4 design job_00049
# (round 4), and that is also where the caption's 2.13-2.45 A figures come
# from - so this file is the structure those numbers describe. Caption it as
# the D4 design, or drop the architecture from the caption and call it "a
# designed subunit", which is true of both branches.
#
# seq0 is the pick: worst Cys-Fe 2.22 A AND the best subunit of the bonded set
# at 1.55 A chain RMSD. seq4 is tighter at the site (2.13 A) but folds to 2.30 A,
# so it would be a worse-looking subunit carrying a better number.
reinitialize
@figures/common.pml

load runs/d4i_g14_len60_scale/validation/predictions_assembly_bonded/job_00049__seq0/job_00049__seq0_model.cif, pred
remove solvent
remove hydrogens

# Chain I is the cluster bonded to chain A's Cys 28, 33, 36, 48 - two to FE1 and
# two to FE2 (runs/d4i_g14_len60_scale/validation/rf3_inputs_assembly_bonded.json).
select site_cys, pred and chain A and resi 28+33+36+48
select cluster,  pred and chain I and resn FES

hide everything
show cartoon, pred and chain A
set cartoon_transparency, 0.72, pred and chain A
color pred_accent, pred and chain A

show sticks, site_cys and sidechain
color pred_accent, site_cys and elem C
color s_yellow, site_cys and elem S

show spheres, cluster
fes_colour pred

python
for resi, fe in ((28, "FE1"), (33, "FE1"), (36, "FE2"), (48, "FE2")):
    sg = f"pred and chain A and resi {resi} and name SG"
    fe_atom = f"pred and chain I and name {fe}"
    cmd.distance(f"sg_{resi}", sg, fe_atom)
    cmd.set("dash_color", "black", f"sg_{resi}")
    print(f"  Cys{resi} SG - {fe}: {cmd.get_distance(sg, fe_atom):.2f} A")
python end

# Optional ghost of the fixed 1OFF motif behind it. Uncomment all three lines.
# load data/motifs/1off_2fe2s/motif.pdb, motif
# align motif and resn FES, cluster
# set cartoon_transparency, 0.85, motif

orient cluster or site_cys
zoom cluster or site_cys, 2.2
hide labels

shoot figures/out/P3_cluster_site.png
