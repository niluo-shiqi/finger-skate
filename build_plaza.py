"""
A skate plaza for the trick brain: a 20 m line of obstacles, all solid, with ramps and ledges around it.

    skate_gpu/Scripts/python build_plaza.py          # writes leap_plaza_scene.xml + plaza.json
"""
import json
import mujoco
import numpy as np
import build_trick_scene as B
import make_park

SC = 1.5
# (what, where its middle is along the line [m], trick to do there)
LINE = [("pencil", 1.5, "ollie"), (None, 3.2, "shuvit"), ("rail", 5.8, "grind"), ("paint", 8.2, "manual"),
        ("match", 11.6, "kickflip"), ("paint", 14.2, "nosemanual"), ("pencils", 17.6, "ollie"), (None, 19.8, "heelflip")]
BOX, CAP, CYL = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER


def plaza(spec):
    w = spec.worldbody
    for t, f, name, rep in (("concrete", "assets/concrete.png", "concrete", 8),):
        tx = spec.add_texture(name=t, type=mujoco.mjtTexture.mjTEXTURE_2D, file=f)
        mt = spec.add_material(name=name, texrepeat=[rep, rep], specular=0.1)
        mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t
    for g in w.geoms:
        if g.name == "floor":
            g.material = "concrete"
    solid = dict(contype=B.GROUND, conaffinity=B.BOARD | B.HAND, solref=B.SOLREF, solimp=B.SOLIMP, friction=[0.8, 0.005, 0.0001])
    ghost = dict(contype=0, conaffinity=0)
    wood, side, conc = [0.80, 0.62, 0.40, 1], [0.60, 0.44, 0.30, 1], [0.62, 0.62, 0.64, 1]

    def pencil(x, col):
        w.add_geom(type=CYL, size=[0.0038, 0.085, 0], pos=[x, 0, 0.0038], euler=[np.pi / 2, 0, 0], rgba=col, **solid)
        w.add_geom(type=CYL, size=[0.0036, 0.008, 0], pos=[x, 0.093, 0.0038], euler=[np.pi / 2, 0, 0], rgba=[0.95, 0.55, 0.6, 1], **ghost)
        w.add_geom(type=CAP, size=[0.0018, 0.004, 0], pos=[x, -0.09, 0.0038], euler=[np.pi / 2, 0, 0], rgba=[0.15, 0.15, 0.15, 1], **ghost)

    for what, x, _ in LINE:
        if what == "pencil":
            pencil(x, [0.98, 0.78, 0.15, 1])
        if what == "pencils":
            pencil(x - 0.011, [0.90, 0.25, 0.2, 1]), pencil(x, [0.2, 0.5, 0.9, 1]), pencil(x + 0.011, [0.2, 0.7, 0.4, 1])
        if what == "match":                                   # one matchstick, 2 mm square (a kickflip goes up, not along: nothing wider fits under it)
            w.add_geom(type=BOX, size=[0.001, 0.12, 0.001], pos=[x, 0, 0.001], rgba=[0.93, 0.80, 0.58, 1], **solid)
            w.add_geom(type=BOX, size=[0.0016, 0.006, 0.0016], pos=[x, 0.122, 0.0016], rgba=[0.85, 0.2, 0.15, 1], **solid)
        if what == "paint":                                   # where to hold the manual
            w.add_geom(type=BOX, size=[0.45, 0.11, 0.0002], pos=[x, 0, 0.0001], rgba=[0.36, 0.28, 0.77, 1], **ghost)
    # scenery, all solid: quarter pipes at both ends, ledges, a funbox and stairs beside the line
    P = make_park.Park(SC)
    P.quarter_pipe("qp_a", x_start=-0.45, radius=0.12, y_half=0.5, facing=+1, n=14)
    P.quarter_pipe("qp_b", x_start=14.6, radius=0.12, y_half=0.5, facing=-1, n=14)
    for k, (x, y) in enumerate(((1.0, 0.36), (3.4, -0.36), (6.6, 0.36), (8.4, -0.36), (10.6, 0.36), (12.6, -0.36))):
        P.box(f"ledge{k}", (x, y, 0.02), (0.3, 0.03, 0.02), material="concrete_block")
        P.box(f"ledgecap{k}", (x, y + (-0.03 if y > 0 else 0.03), 0.0395), (0.3, 0.002, 0.0015), material="metal")
    for k, x in enumerate((2.2, 5.2, 9.6, 11.8)):
        s = 1 if k % 2 else -1
        P.box(f"fun_top{k}", (x, 0.40 * s, 0.0175), (0.12, 0.13, 0.0175))
        for e in (-1, 1):
            P.box(f"fun_ramp{k}{e}", (x + e * 0.195, 0.40 * s, 0.0155), (0.0845, 0.13, 0.002), pitch=e * 0.2295)
    for i in range(4):
        P.box(f"stair{i}", (4.2 + 0.05 * i, 0.42, 0.005 * (4 - i)), (0.025, 0.14, 0.005 * (4 - i)), material="concrete_block")
    cols = dict(wood=wood, wood_side=side, metal=[0.75, 0.76, 0.79, 1], concrete_block=conc)
    for kind, d in P.items:
        kw = solid if d.get("col", True) else ghost
        if kind == "box":
            w.add_geom(type=BOX, size=d["h"], pos=d["c"], euler=[0, d["pitch"], 0], rgba=cols[d["mat"]], **kw)
        elif kind == "capsule":
            w.add_geom(type=CAP, fromto=[*d["p0"], *d["p1"]], size=[d["r"], 0, 0], rgba=cols[d["mat"]], **kw)


if __name__ == "__main__":
    B.build("leap_scene.xml", "leap_plaza_scene.xml", extra=plaza)
    json.dump(LINE, open("plaza.json", "w"))
