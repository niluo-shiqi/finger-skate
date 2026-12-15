"""
Generate a realistic-looking fingerboard for MuJoCo.

Writes:
    board.xml                      the board body (include it from your scene)
    assets/deck_top.obj            deck shape (concave, kicked nose/tail, rounded ends)
    assets/deck_graphic.obj        thin shell on the underside that carries the graphic
    assets/grip.png                grip tape texture
    assets/deck_graphic.png        bottom graphic (placeholder unless you pass --graphic)

Usage:
    python make_board.py                         # real fingerboard size (~96 x 30 mm)
    python make_board.py --scale 1.5             # bigger board, e.g. to match a big robot hand
    python make_board.py --graphic my_art.png    # your own deck art (aim for ~1024 x 320, nose on the right)

The LEAP scene builder calls this for you at scale 1.5 (board_leap.xml), so you rarely need --scale.
Your deck art is never overwritten unless you pass --graphic.

Looks vs physics: the pretty meshes are visual only. Collisions use simple boxes and
spheres underneath (hidden in group 3), which is what keeps the sim fast and stable.
Wheels spin on their own hinges, and the trucks steer when you lean the deck, like real ones.
"""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------- real fingerboard dimensions (meters, scale = 1) ----------------
L = 0.096            # deck length
W = 0.030            # deck width
T = 0.0022           # deck thickness
KICK_LEN = 0.018     # length of each kick, measured along x from where it starts bending
BEND = 0.005         # how gradually the deck bends into the kick
KICK_DEG = 20.0
CONCAVE = 0.0007     # rails sit this much higher than the deck center
WHEEL_R = 0.00375    # 7.5 mm wheels
WHEEL_W = 0.0035
TRUCK_X = 0.031      # truck position from deck center
WHEEL_Y = 0.0115     # wheel center from deck centerline
STACK = 0.0040       # wheel center to deck bottom (truck height)
DECK_MASS, TRUCK_MASS, WHEEL_MASS = 0.006, 0.0008, 0.0004
KINGPIN_DEG = 45.0   # hanger pivot axis, degrees from vertical. 45 -> lean 1 degree, trucks turn ~1 degree
TRUCK_RANGE = 0.35   # max hanger rotation, rad
BUSHING_K = 0.03     # bushing stiffness, N*m/rad at scale 1 (scaled by scale^3). Lower = looser trucks
BUSHING_D = 0.0005   # bushing damping


# ---------------- deck shape ----------------
def half_width(s):
    """Rounded nose/tail: the outline is a rectangle with semicircle ends."""
    r = W / 2
    d = np.abs(s) - (L / 2 - r)
    return np.where(d > 0, np.sqrt(np.clip(r * r - d * d, 0.0, None)), r)


def center_z(s):
    """Flat middle, smooth bend, then a straight kick at KICK_DEG."""
    xk = L / 2 - KICK_LEN
    d = np.abs(s) - xk
    tn = math.tan(math.radians(KICK_DEG))
    return np.where(d <= 0, 0.0, np.where(d < BEND, tn * d * d / (2 * BEND), tn * (d - BEND / 2)))


def build_shell(z_top, z_bot, ns=121, nv=17):
    """Closed shell between two surfaces that follow the deck outline.
    Returns parts dict: name -> (verts Nx3, uv Nx2, faces Mx3), each part with its own vertices
    so MuJoCo shades the edges sharp. Also returns a shared-index copy for validation."""
    eps = 5e-5
    s = (L / 2 - eps) * np.sin(np.linspace(-np.pi / 2, np.pi / 2, ns))   # denser near the tips
    v = np.linspace(-1.0, 1.0, nv)
    S, V = np.meshgrid(s, v, indexing="ij")
    Y = V * half_width(S)
    top = np.stack([S, Y, z_top(S, V)], -1)
    bot = np.stack([S, Y, z_bot(S, V)], -1)

    def uv_top(P):
        return np.stack([(P[..., 0] + L / 2) / L, (P[..., 1] + W / 2) / W], -1)

    def uv_bottom(P):  # read correctly when looking up at the underside, nose on the right
        return np.stack([(P[..., 0] + L / 2) / L, (W / 2 - P[..., 1]) / W], -1)

    def grid_faces(n0, n1, flip):
        f = []
        for i in range(n0 - 1):
            for j in range(n1 - 1):
                a, b, c, d = i * n1 + j, (i + 1) * n1 + j, (i + 1) * n1 + j + 1, i * n1 + j + 1
                f += [(a, c, b), (a, d, c)] if flip else [(a, b, c), (a, c, d)]
        return np.array(f)

    parts = {}
    parts["top"] = (top.reshape(-1, 3), uv_top(top).reshape(-1, 2), grid_faces(ns, nv, flip=False))
    parts["bottom"] = (bot.reshape(-1, 3), uv_bottom(bot).reshape(-1, 2), grid_faces(ns, nv, flip=True))

    # walls: a ring around the outline (j = 0 rail, i = end, j = nv-1 rail, i = 0 end)
    ring = ([(i, nv - 1) for i in range(ns)] + [(ns - 1, j) for j in range(nv - 2, -1, -1)]
            + [(i, 0) for i in range(ns - 2, -1, -1)] + [(0, j) for j in range(1, nv)])
    rt = np.array([top[i, j] for i, j in ring])
    rb = np.array([bot[i, j] for i, j in ring])
    n = len(ring)
    wall_v = np.concatenate([rt, rb])
    wall_f = []
    for k in range(n - 1):
        a, b, c, d = k, k + 1, n + k + 1, n + k
        wall_f += [(a, b, c), (a, c, d)]
    parts["walls"] = (wall_v, uv_top(wall_v), np.array(wall_f))

    # shared-index version (same triangles) to check the shell is closed and outward-facing
    nt = ns * nv
    idx = lambda i, j: i * nv + j
    shared_v = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3)])
    shared_f = [parts["top"][2], parts["bottom"][2] + nt]
    ring_t = np.array([idx(i, j) for i, j in ring])
    ring_b = ring_t + nt
    shared_f.append(np.array([(ring_t[k], ring_t[k + 1], ring_b[k + 1]) for k in range(n - 1)]
                             + [(ring_t[k], ring_b[k + 1], ring_b[k]) for k in range(n - 1)]))
    return parts, (shared_v, np.concatenate(shared_f))


def check_closed(verts, faces, name):
    edges = {}
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            if a == b:
                continue
            edges[(a, b)] = edges.get((a, b), 0) + 1
    bad = [e for e, c in edges.items() if c != 1 or edges.get((e[1], e[0]), 0) != 1]
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    vol = np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6
    assert not bad, f"{name}: {len(bad)} open or flipped edges"
    assert vol > 0, f"{name}: volume {vol} (faces point inward)"
    return vol


def write_obj(path, parts, names, scale):
    lines, off = ["# generated by make_board.py"], 0
    for nm in names:
        v, uv, f = parts[nm]
        lines += [f"v {x * scale:.7f} {y * scale:.7f} {z * scale:.7f}" for x, y, z in v]
        lines += [f"vt {a:.5f} {b:.5f}" for a, b in uv]
        lines += [f"f {a + off + 1}/{a + off + 1} {b + off + 1}/{b + off + 1} {c + off + 1}/{c + off + 1}"
                  for a, b, c in f]
        off += len(v)
    path.write_text("\n".join(lines) + "\n")


# ---------------- textures ----------------
def make_grip(path, w=1024, h=320, seed=0):
    rng = np.random.default_rng(seed)
    base = 38 + rng.normal(0, 14, (h, w))
    sparkle = rng.random((h, w)) > 0.985
    base[sparkle] += 45
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    img.convert("RGB").save(path)


def make_placeholder_graphic(path, w=1024, h=320):
    x = np.linspace(0, 1, w)[None, :, None]
    c0, c1 = np.array([255, 112, 87]), np.array([92, 72, 196])
    grad = (c0 * (1 - x) + c1 * x) * np.ones((h, 1, 1))
    img = Image.fromarray(grad.astype(np.uint8)).convert("RGBA")
    stripes = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ds = ImageDraw.Draw(stripes)
    for k in range(7):  # some faint stripes
        cx = 140 + k * 120
        ds.polygon([(cx, 0), (cx + 40, 0), (cx - 60, h), (cx - 100, h)], fill=(255, 255, 255, 45))
    img = Image.alpha_composite(img, stripes).convert("RGB")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=78)
    except TypeError:
        font = ImageFont.load_default()
    d.text((w / 2, h / 2), "FINGER SKATE", font=font, fill=(255, 250, 240), anchor="mm")
    d.text((w - 30, h / 2), "NOSE >", font=ImageFont.load_default(), fill=(255, 255, 255), anchor="rm")
    img.save(path)


# ---------------- MJCF ----------------
def board_xml(sc):
    m = sc ** 3  # mass scales with volume
    f = lambda *xs: " ".join(f"{x * sc:.6g}" for x in xs)
    tn = math.tan(math.radians(KICK_DEG))
    xk = L / 2 - KICK_LEN
    # collision boxes: flat center + two kicks starting where the bend ends
    c_half = xk + BEND / 2
    kx0, kz0 = xk + BEND, tn * BEND / 2
    k_len = (L / 2 - kx0) / math.cos(math.radians(KICK_DEG))
    kcx, kcz = kx0 + k_len / 2 * math.cos(math.radians(KICK_DEG)), kz0 + k_len / 2 * math.sin(math.radians(KICK_DEG))
    ang = math.radians(KICK_DEG)
    deck_z = WHEEL_R + STACK + T / 2           # world height of deck mid-plane
    wz = -(STACK + T / 2)                       # wheel center relative to board origin

    # Steerable trucks. Each hanger pivots on a hinge tilted KINGPIN_DEG from vertical, with the top
    # leaning toward its end of the board (like a real truck: pivot cup outboard, kingpin inboard).
    # The wheels have to stay flat on the ground, so when the deck leans the hinge is forced to turn:
    # lean toward a rail and the board curves that way. A spring on the hinge plays the bushings.
    ka = math.radians(KINGPIN_DEG)
    hz = wz + 0.0008                            # hanger axle height, relative to the board origin
    yh = WHEEL_Y - WHEEL_W / 2 - 0.0002
    trucks, excludes = [], []
    for tx, tname in ((TRUCK_X, "front"), (-TRUCK_X, "back")):
        sgn = 1.0 if tx > 0 else -1.0
        axis = f"{sgn * math.sin(ka):.5f} 0 {math.cos(ka):.5f}"
        wheels = []
        for wy, side in ((WHEEL_Y, "l"), (-WHEEL_Y, "r")):
            wname = f"wheel_{tname}_{side}"
            excludes.append(f'    <exclude body1="board" body2="{wname}"/>')   # no wheelbite (yet)
            wheels.append(f"""
        <body name="{wname}" pos="{f(0, wy, wz - hz)}">
          <joint name="{wname}" type="hinge" axis="0 1 0" damping="{2e-8 * sc ** 5:.3g}" armature="{1e-8 * sc ** 5:.3g}"/>
          <geom class="board_vis" type="cylinder" size="{f(WHEEL_R, WHEEL_W / 2)}" euler="1.5708 0 0" material="urethane" mass="{WHEEL_MASS * m * 0.5:.6g}"/>
          <geom class="board_vis" type="cylinder" size="{f(WHEEL_R * 0.45, WHEEL_W / 2 + 0.0001)}" euler="1.5708 0 0" material="bearing" mass="{WHEEL_MASS * m * 0.1:.6g}"/>
          <geom class="board_col" name="{wname}_col" type="sphere" size="{f(WHEEL_R)}" friction="0.9 0.005 0.0001" mass="{WHEEL_MASS * m * 0.4:.6g}"/>
        </body>""")
        trucks.append(f"""
      <!-- {tname} truck: baseplate + kingpin are bolted to the deck, the hanger steers -->
      <geom class="board_vis" type="box" size="{f(0.0045, 0.0055, 0.0006)}" pos="{f(tx, 0, -T / 2 - 0.0006)}" material="metal" mass="{TRUCK_MASS * m / 3:.6g}"/>
      <geom class="board_vis" type="cylinder" size="{f(0.0011, (STACK - 0.0012) / 2)}" pos="{f(tx, 0, wz + 0.0008 + (STACK - 0.0012) / 2)}" material="metal" mass="{TRUCK_MASS * m / 3:.6g}"/>
      <body name="truck_{tname}" pos="{f(tx, 0, hz)}">
        <joint name="truck_{tname}" type="hinge" axis="{axis}" range="-{TRUCK_RANGE} {TRUCK_RANGE}"
               stiffness="{BUSHING_K * sc ** 3:.4g}" damping="{BUSHING_D * sc ** 3:.4g}" armature="{1e-7 * sc ** 5:.3g}"/>
        <geom class="board_vis" type="capsule" size="{f(0.0013)}" fromto="{f(0, -yh, 0, 0, yh, 0)}" material="metal" mass="{TRUCK_MASS * m / 3:.6g}"/>
        <geom class="board_col" name="hanger_{tname}" type="capsule" size="{f(0.0013)}" fromto="{f(0, -yh, 0, 0, yh, 0)}" friction="0.15 0.005 0.0001" mass="{1e-5 * m:.3g}"/>{"".join(wheels)}
      </body>""")

    return f"""<!-- generated by make_board.py (scale {sc}). Include from your scene: <include file="board.xml"/> -->
<mujoco>
  <asset>
    <texture name="grip" type="2d" file="assets/grip.png"/>
    <texture name="deck_graphic" type="2d" file="assets/deck_graphic.png"/>
    <material name="grip" texture="grip" specular="0.05" shininess="0.1"/>
    <material name="deck_graphic" texture="deck_graphic" specular="0.4" shininess="0.6"/>
    <material name="metal" rgba="0.72 0.73 0.76 1" specular="0.9" shininess="0.8" reflectance="0.2"/>
    <material name="urethane" rgba="0.96 0.94 0.86 1" specular="0.3" shininess="0.4"/>
    <material name="bearing" rgba="0.25 0.25 0.28 1" specular="0.8" shininess="0.8"/>
    <mesh name="deck_top" file="assets/deck_top.obj" scale="{sc} {sc} {sc}"/>
    <mesh name="deck_graphic" file="assets/deck_graphic.obj" scale="{sc} {sc} {sc}"/>
  </asset>

  <default>
    <default class="board_vis">
      <geom contype="0" conaffinity="0" group="1"/>
    </default>
    <default class="board_col">
      <geom group="3" rgba="0.2 0.8 0.3 0.4" condim="3"/>
    </default>
  </default>

  <worldbody>
    <body name="board" pos="0 0 {deck_z * sc:.6g}">
      <freejoint name="board_free"/>
      <!-- looks -->
      <geom class="board_vis" type="mesh" mesh="deck_top" material="grip" mass="{1e-5 * m:.3g}"/>
      <geom class="board_vis" type="mesh" mesh="deck_graphic" material="deck_graphic" mass="{1e-6 * m:.3g}"/>
      <!-- physics: flat center + kicked tail (-x) and nose (+x). Names are used by the env -->
      <geom class="board_col" name="deck" type="box" size="{f(c_half, W / 2, T / 2)}" mass="{DECK_MASS * m * 0.6:.6g}" friction="1.0 0.01 0.001"/>
      <geom class="board_col" name="tail" type="box" size="{f(k_len / 2, W / 2 * 0.85, T / 2)}" pos="{f(-kcx, 0, kcz)}" euler="0 {ang:.4f} 0" mass="{DECK_MASS * m * 0.2:.6g}" friction="1.0 0.01 0.001"/>
      <geom class="board_col" name="nose" type="box" size="{f(k_len / 2, W / 2 * 0.85, T / 2)}" pos="{f(kcx, 0, kcz)}" euler="0 {-ang:.4f} 0" mass="{DECK_MASS * m * 0.2:.6g}" friction="1.0 0.01 0.001"/>
      <!-- steerable trucks; hangers collide with low friction so the board can grind; wheels spin -->{"".join(trucks)}
      <camera name="track" mode="trackcom" pos="{f(0.12, -0.22, 0.14)}" xyaxes="0.878 0.479 0 -0.207 0.379 0.902"/>
      <camera name="track_palm" mode="trackcom" pos="{f(0.12, 0.22, 0.14)}" xyaxes="-0.878 0.479 0 -0.207 -0.379 0.902"/>
    </body>
  </worldbody>
  <contact>
{chr(10).join(excludes)}
  </contact>
</mujoco>
"""


def generate(scale=1.0, graphic=None, out=".", name="board.xml"):
    out = Path(out)
    (out / "assets").mkdir(parents=True, exist_ok=True)
    # deck meshes are written at real size; board.xml scales them, so every scale shares these files
    mid = lambda S, V: center_z(S) + CONCAVE * V ** 2
    deck_parts, deck_shared = build_shell(lambda S, V: mid(S, V) + T / 2, lambda S, V: mid(S, V) - T / 2)
    check_closed(*deck_shared, "deck")
    write_obj(out / "assets" / "deck_top.obj", deck_parts, ["top", "bottom", "walls"], 1.0)
    # graphic: thin shell hugging the underside
    g_parts, g_shared = build_shell(lambda S, V: mid(S, V) - T / 2 - 0.00004, lambda S, V: mid(S, V) - T / 2 - 0.00012)
    check_closed(*g_shared, "graphic")
    write_obj(out / "assets" / "deck_graphic.obj", g_parts, ["top", "bottom", "walls"], 1.0)

    if not (out / "assets" / "grip.png").exists():
        make_grip(out / "assets" / "grip.png")
    graphic_png = out / "assets" / "deck_graphic.png"
    if graphic:
        Image.open(graphic).convert("RGB").save(graphic_png)
    elif not graphic_png.exists():          # never overwrite art you already made
        make_placeholder_graphic(graphic_png)

    (out / name).write_text(board_xml(scale))
    deck_top = (WHEEL_R + STACK + T) * scale
    print(f"wrote {name} at scale {scale}; deck top is {deck_top * 1000:.1f} mm off the floor")
    return deck_top


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--graphic", default=None, help="your own deck art PNG/JPG, nose on the right")
    p.add_argument("--name", default="board.xml", help="output file, e.g. board_leap.xml")
    p.add_argument("--out", default=".")
    args = p.parse_args()
    generate(args.scale, args.graphic, args.out, args.name)


if __name__ == "__main__":
    main()
