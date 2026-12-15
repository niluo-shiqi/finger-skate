"""
Generate a fingerboard skatepark.

Writes:
    park.xml            ramps, ledge, rail, stairs, quarter pipes (include it from a scene)
    park_scene.xml      finger_skate.xml + park + concrete floor, ready to view
    assets/concrete.png

Usage:
    python make_park.py                # match a scale-1 board
    python watch.py --random --park

The LEAP scene builder calls this for you at scale 1.5 (park_leap.xml).

Layout (board starts at the origin rolling toward +x):

   quarter pipe <- start -> flat bar (side) / ledge (side) -> funbox -> kicker + stair set w/ handrail -> quarter pipe

Training scenes stay flat (finger_skate.xml). The park is for later levels and for fun.
Every surface you can touch is a box, capsule or convex wedge, so collisions stay robust.
"""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

LANE_W = 0.25   # width of the main runway features (m, at scale 1)


class Park:
    def __init__(self, sc):
        self.sc = sc
        self.items = []    # (kind, dict) for xml + preview
        self.meshes = []   # (name, vertices Nx3)

    # all sizes are given at scale 1 and multiplied here
    def box(self, name, center, half, pitch=0.0, material="wood", collide=True, friction=0.8):
        self.items.append(("box", dict(name=name, c=np.array(center) * self.sc, h=np.array(half) * self.sc,
                                       pitch=pitch, mat=material, col=collide, fr=friction)))

    def capsule(self, name, p0, p1, r, material="metal", friction=0.3):
        self.items.append(("capsule", dict(name=name, p0=np.array(p0) * self.sc, p1=np.array(p1) * self.sc,
                                           r=r * self.sc, mat=material, fr=friction)))

    def wedge(self, name, x0, length, height, y_half, up=True, z0=0.0, material="wood"):
        """Triangular ramp. up=True rises toward +x."""
        x1 = x0 + length
        lo, hi = (x0, x1) if up else (x1, x0)
        v = []
        for y in (-y_half, y_half):
            v += [(lo, y, z0), (hi, y, z0), (hi, y, z0 + height)]
        verts = np.array(v) * self.sc
        self.meshes.append((name, verts))
        self.items.append(("wedge", dict(name=name, mesh=name, v=verts, mat=material)))

    def quarter_pipe(self, name, x_start, radius, y_half, facing=-1, n=18, deck=0.06, thick=0.004):
        """Curved ramp built from n flat segments. facing=-1: rider comes from -x (ramp rises toward +x)."""
        s = facing * -1  # +1: rises toward +x
        pts = [(x_start + s * radius * math.sin(t), radius - radius * math.cos(t))
               for t in np.linspace(0, math.pi / 2, n + 1)]
        for k in range(n):
            (xa, za), (xb, zb) = pts[k], pts[k + 1]
            dx, dz = xb - xa, zb - za
            chord = math.hypot(dx, dz)
            phi = math.atan2(dz, dx)
            ox, oz = math.sin(phi), -math.cos(phi)              # outward (behind the riding surface)
            if s < 0:
                ox, oz = -ox, -oz
            cx, cz = (xa + xb) / 2 + ox * thick / 2, (za + zb) / 2 + oz * thick / 2
            self.box(f"{name}_seg{k}", (cx, 0, cz), (chord / 2 + 0.0005, y_half, thick / 2), pitch=-phi)
            # solid fill under the curve: visual only
            lo_z = min(za, zb)
            if lo_z > 0.002:
                self.box(f"{name}_fill{k}", ((xa + xb) / 2, 0, lo_z / 2),
                         (abs(dx) / 2 + 0.0004, y_half, lo_z / 2), material="wood_side", collide=False)
        top_x = x_start + s * radius
        self.box(f"{name}_back", (top_x + s * thick / 2, 0, radius / 2), (thick / 2, y_half, radius / 2), material="wood_side")
        self.box(f"{name}_deck", (top_x + s * (deck / 2), 0, radius - thick / 2), (deck / 2, y_half, thick / 2))
        self.box(f"{name}_deckfill", (top_x + s * (deck / 2), 0, (radius - thick) / 2),
                 (deck / 2, y_half, (radius - thick) / 2), material="wood_side", collide=False)
        self.capsule(f"{name}_coping", (top_x, -y_half, radius), (top_x, y_half, radius), 0.0028)

    # ------------------------------------------------------------------
    def build(self):
        yh = LANE_W / 2
        # behind the start: quarter pipe facing +x, so you can roll back and forth
        self.quarter_pipe("qp_back", x_start=-0.35, radius=0.08, y_half=yh, facing=+1)

        # side lane: grind ledge (with steel edge) and a flat bar
        self.box("ledge", (0.45, 0.19, 0.011), (0.22, 0.018, 0.011), material="concrete_block")
        self.capsule("ledge_edge", (0.23, 0.172, 0.022), (0.67, 0.172, 0.022), 0.0015)
        self.capsule("flatbar", (0.25, -0.19, 0.016), (0.70, -0.19, 0.016), 0.0018)
        for x in (0.28, 0.67):
            self.box(f"flatbar_post_{x}", (x, -0.19, 0.008), (0.0015, 0.0015, 0.008), material="metal", collide=False)
        for x in (0.27, 0.68):
            self.box(f"flatbar_foot_{x}", (x, -0.19, 0.001), (0.012, 0.006, 0.001), material="metal")

        # funbox: up, flat, down
        h = 0.025
        self.wedge("funbox_up", 0.80, 0.08, h, yh, up=True)
        self.box("funbox_top", (0.94, 0, h / 2), (0.06, yh, h / 2))
        self.wedge("funbox_down", 1.00, 0.08, h, yh, up=False)

        # kicker up to a platform, then 3 stairs down with a handrail
        ph = 0.03
        self.wedge("stair_kicker", 1.25, 0.10, ph, yh, up=True)
        self.box("stair_platform", (1.45, 0, ph / 2), (0.10, yh, ph / 2))
        tread, rise = 0.025, ph / 3
        for k in range(3):
            top = ph - (k + 1) * rise
            if top > 0:
                self.box(f"stair_{k}", (1.55 + tread * (k + 0.5), 0, top / 2), (tread / 2, yh, top / 2))
        hy = 0.07
        rail_h = 0.016
        self.capsule("handrail", (1.48, hy, ph + rail_h), (1.55, hy, ph + rail_h), 0.0016)
        self.capsule("handrail_down", (1.55, hy, ph + rail_h), (1.55 + 3 * tread, hy, rail_h), 0.0016)
        for x, z in ((1.48, ph), (1.55, ph), (1.55 + 3 * tread, 0.0)):
            self.box(f"handrail_post_{x}", (x, hy, z + rail_h / 2), (0.0012, 0.0012, rail_h / 2), material="metal", collide=False)

        # far end: quarter pipe facing -x
        self.quarter_pipe("qp_front", x_start=2.0, radius=0.08, y_half=yh, facing=-1)

    # ------------------------------------------------------------------
    def xml(self):
        f = lambda xs: " ".join(f"{x:.6g}" for x in xs)
        mesh_xml = "\n".join(f'    <mesh name="{n}" vertex="{f(v.ravel())}"/>' for n, v in self.meshes)
        body = []
        for kind, d in self.items:
            if kind == "box":
                col = "" if d["col"] else ' contype="0" conaffinity="0"'
                body.append(f'    <geom name="{d["name"]}" type="box" size="{f(d["h"])}" pos="{f(d["c"])}" '
                            f'euler="0 {d["pitch"]:.5f} 0" material="{d["mat"]}" friction="{d["fr"]} 0.005 0.0001"{col}/>')
            elif kind == "capsule":
                body.append(f'    <geom name="{d["name"]}" type="capsule" size="{d["r"]:.6g}" fromto="{f(d["p0"])} {f(d["p1"])}" '
                            f'material="{d["mat"]}" friction="{d["fr"]} 0.005 0.0001"/>')
            elif kind == "wedge":
                body.append(f'    <geom name="{d["name"]}" type="mesh" mesh="{d["mesh"]}" material="{d["mat"]}" friction="0.8 0.005 0.0001"/>')
        sc = self.sc
        return f"""<!-- generated by make_park.py (scale {sc}) -->
<mujoco>
  <asset>
    <texture name="concrete" type="2d" file="assets/concrete.png"/>
    <material name="concrete" texture="concrete" texrepeat="{12 / sc:.3g} {12 / sc:.3g}" specular="0.1"/>
    <material name="concrete_block" texture="concrete" texrepeat="1 1" rgba="0.85 0.85 0.85 1" specular="0.1"/>
    <material name="wood" rgba="0.80 0.66 0.47 1" specular="0.15"/>
    <material name="wood_side" rgba="0.62 0.48 0.33 1" specular="0.1"/>
{mesh_xml}
  </asset>
  <worldbody>
    <camera name="park_overview" pos="{f(np.array([0.85, -2.0, 1.13]) * sc)}" xyaxes="1 0 0 0 0.49 0.87"/>
{chr(10).join(body)}
  </worldbody>
</mujoco>
"""


def make_concrete(path, n=512, seed=1):
    rng = np.random.default_rng(seed)
    big = Image.fromarray((rng.random((n // 8, n // 8)) * 255).astype(np.uint8)).resize((n, n), Image.BICUBIC)
    fine = rng.normal(0, 10, (n, n))
    a = 168 + (np.asarray(big, float) - 128) * 0.12 + fine
    speck = rng.random((n, n)) > 0.996
    a[speck] -= 40
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5))
    rgb = np.stack([np.asarray(img)] * 3, -1).astype(float) * np.array([1.0, 0.99, 0.96])
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)


def make_scene(src="finger_skate.xml", dst="park_scene.xml"):
    s = Path(src).read_text()
    s = s.replace('<include file="board.xml"/>', '<include file="board.xml"/>\n  <include file="park.xml"/>')
    s = s.replace('material="grid" friction="0.8', 'material="concrete" friction="0.8')
    s = s.replace('<mujoco model="finger_skate">', '<mujoco model="finger_skate_park">')
    Path(dst).write_text(s)


def generate(scale=1.0, name="park.xml", write_scene=True):
    Path("assets").mkdir(exist_ok=True)
    if not (Path("assets") / "concrete.png").exists():
        make_concrete(Path("assets") / "concrete.png")
    park = Park(scale)
    park.build()
    Path(name).write_text(park.xml())
    if write_scene:
        make_scene()   # park_scene.xml for the simple two-finger hand
    print(f"wrote {name} ({len(park.items)} pieces, scale {scale})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--name", default="park.xml")
    args = p.parse_args()
    generate(args.scale, args.name, write_scene=(args.name == "park.xml"))


if __name__ == "__main__":
    main()
