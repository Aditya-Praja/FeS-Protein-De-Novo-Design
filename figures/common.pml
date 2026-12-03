# Shared look for the four poster panels. Every panel sources this first.
# Two colours carry meaning across the whole set and are used nowhere else:
#   design_grey = designed or experimental structure (the reference)
#   pred_accent = anything a predictor produced
# ghost_grey is de-emphasis only, never a third meaning -- which is why P1's
# highlighted subunit is design_grey against ghosted copies rather than the
# accent: in P1 nothing is predicted, and spending the accent there would make
# the P2 pair mean less.

# Pin the viewport to the output aspect (3600 x 2400 = 3:2). orient and zoom
# frame against the viewport, so without this a panel rendered in an
# interactive window and one rendered with `pymol -cq` (default 640 x 480, 4:3)
# come out framed differently -- which would break the P2a/P2b pair silently,
# since both would still look fine on their own.
viewport 1200, 800

set orthoscopic, 1
set depth_cue, 0
set ray_trace_fog, 0
set two_sided_lighting, 1
set specular, 0.15
bg_color white
set ray_opaque_background, 1
set antialias, 2
set hash_max, 600

set cartoon_fancy_helices, 1
set cartoon_transparency, 0
set sphere_scale, 0.42
set stick_radius, 0.18
set dash_gap, 0.45
set dash_width, 2.6
set dash_radius, 0.10

set_color design_grey, [0.58, 0.58, 0.61]
set_color ghost_grey,  [0.84, 0.84, 0.86]
set_color pred_accent, [0.09, 0.42, 0.78]
set_color fe_brown,    [0.80, 0.36, 0.08]
set_color s_yellow,    [0.95, 0.78, 0.13]

python
from pymol import cmd

def fes_colour(obj):
    """Identical Fe and S colours in all four panels."""
    cmd.color("fe_brown", f"{obj} and resn FES and elem Fe")
    cmd.color("s_yellow", f"{obj} and resn FES and elem S")

def edge(obj, c1, c2, name):
    """Dash the CLOSEST ATOM PAIR between two FES clusters.

    Edge-to-edge, not centroid-to-centroid: the 14 A electron-transfer cutoff is
    defined on edge distance, and the two differ by ~2 A for a [2Fe-2S] cluster.
    Drawing a centroid separation under an edge-distance caption would overstate
    the margin on every panel it appears in.
    """
    m1 = cmd.get_model(f"{obj} and chain {c1} and resn FES")
    m2 = cmd.get_model(f"{obj} and chain {c2} and resn FES")
    best = None
    for a in m1.atom:
        for b in m2.atom:
            d = sum((x - y) ** 2 for x, y in zip(a.coord, b.coord)) ** 0.5
            if best is None or d < best[0]:
                best = (d, a.index, b.index)
    cmd.distance(name, f"{obj} and index {best[1]}", f"{obj} and index {best[2]}")
    cmd.set("dash_color", "black", name)
    print(f"  {name}: {best[0]:.2f} A")
    return best[0]

def shoot(path):
    """Ray at twice the 300 dpi print size of a 6 x 4 in panel (1800 x 1200),
    so the panel can be downsampled rather than upscaled."""
    cmd.png(path, width=3600, height=2400, dpi=600, ray=1)
    print(f"  wrote {path}")
python end
