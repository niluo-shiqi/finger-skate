"""
Build the LEAP hand finger-skate scenes from MuJoCo Menagerie's leap_hand.

Needs the Menagerie leap_hand folder next to this script:
    skateboard/leap_hand/right_hand.xml
    skateboard/leap_hand/assets/*.obj

    python build_leap_scene.py            # LEAP is ~1.5x a human hand, so the board/park are 1.5x too

Writes:
    board_leap.xml, park_leap.xml         board + park at the LEAP scale
    leap_scene.xml                        flat ground (for training)
    leap_park_scene.xml                   skatepark
    leap_config.json                      which actuators the policy controls, start pose, etc. (read by the env)

How the hand is set up, like a real fingerboarder:
  - palm hangs above the board, fingers pointing down
  - index finger over the front of the board, middle finger over the back
  - index + middle are controlled (4 joints each: mcp, rot, pip, dip)
  - ring finger + thumb are held curled in a loose fist by their own position actuators
  - the whole hand rides on a floating xyz wrist that can also turn (yaw), gravity-compensated.
    The palm is placed so the turn pivots around the point between the two fingertips.
"""
import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import make_board
import make_park

# start pose of the two skating fingers, and the held "fist" pose for the rest (radians)
INIT = {"if_mcp": 0.4, "if_rot": 0.0, "if_pip": 0.3, "if_dip": 0.2,
        "mf_mcp": 0.4, "mf_rot": 0.0, "mf_pip": 0.3, "mf_dip": 0.2}
HELD = {"rf_mcp": 1.6, "rf_rot": 0.0, "rf_pip": 1.4, "rf_dip": 1.2,
        "th_cmc": 1.2, "th_axl": 0.6, "th_mcp": 0.6, "th_ipl": 0.6}
FINGER_TIP = np.array([0.0, -0.048, 0.015])   # fingertip point in the distal body frame (approx. end of the white tip)
THUMB_TIP = np.array([0.0, -0.045, -0.015])
CLEARANCE = 0.004                              # start with fingertips this far above the deck (m, before scaling)

# palm orientation in the world: palm x (finger direction) -> world -z (down),
# palm y (index -> middle is -y) -> world +x (index in front), palm z -> world -y
R_WORLD_PALM = np.array([[0.0, 1.0, 0.0],
                         [0.0, 0.0, -1.0],
                         [-1.0, 0.0, 0.0]])


# ---------------- small kinematics helpers ----------------
def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def axis_angle(axis, a):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def forward_kinematics(palm, q, R0):
    """Body frames (rotation, position) relative to the palm origin, palm rotated by R0.
    Every LEAP joint sits at its body origin with axis (0, 0, -1)."""
    out = {}

    def walk(b, R, p):
        pos = np.array([float(v) for v in b.get("pos", "0 0 0").split()])
        quat = np.array([float(v) for v in b.get("quat", "1 0 0 0").split()])
        p = p + R @ pos
        R = R @ quat_to_mat(quat)
        j = b.find("joint")
        if j is not None:
            R = R @ axis_angle([0, 0, -1], q.get(j.get("name"), 0.0))
        out[b.get("name")] = (R, p)
        for c in b.findall("body"):
            walk(c, R, p)

    for c in palm.findall("body"):
        walk(c, R0, np.zeros(3))
    return out


# ---------------- scene template ----------------
SCENE = """<mujoco model="leap_finger_skate">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.7 0.9" rgb2="0.1 0.1 0.15" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.85" rgb2="0.72 0.72 0.76" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 40" reflectance="0.05"/>
  </asset>
  <default>
    <default class="leap_wrist">
      <joint type="slide" damping="30" armature="0.01"/>
      <position kp="600" forcerange="-30 30"/>
    </default>
  </default>
  <worldbody>
    <light pos="0 -0.6 1.8" dir="0 0.3 -1" directional="true" castshadow="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="FLOOR_MAT" friction="0.8 0.005 0.0001"/>
    <body name="wrist" pos="0 0 WRIST_Z" gravcomp="1">
      <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
      <joint name="wrist_x" class="leap_wrist" axis="1 0 0" range="-0.8 40"/>
      <joint name="wrist_y" class="leap_wrist" axis="0 1 0" range="-1.5 1.5"/>
      <joint name="wrist_z" class="leap_wrist" axis="0 0 1" range="-0.1 0.2"/>
      <joint name="wrist_yaw" type="hinge" axis="0 0 1" damping="2" armature="0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="wrist_x" joint="wrist_x" class="leap_wrist" ctrlrange="-0.8 40"/>
    <position name="wrist_y" joint="wrist_y" class="leap_wrist" ctrlrange="-1.5 1.5"/>
    <position name="wrist_z" joint="wrist_z" class="leap_wrist" ctrlrange="-0.1 0.2"/>
    <position name="wrist_yaw" joint="wrist_yaw" kp="20" ctrlrange="-12.6 12.6" forcerange="-5 5"/>
  </actuator>
</mujoco>
"""


def build(leap_xml, scale, out_dir="."):
    out = Path(out_dir)
    leap = ET.parse(leap_xml).getroot()
    palm = leap.find("worldbody/body")

    # ---- where do the fingertips end up? (all numbers below are at LEAP's real size) ----
    fk = forward_kinematics(palm, {**INIT, **HELD}, R_WORLD_PALM)
    tip = {f: fk[b][1] + fk[b][0] @ FINGER_TIP for f, b in (("index", "if_ds"), ("middle", "mf_ds"), ("ring", "rf_ds"))}
    tip["thumb"] = fk["th_ds"][1] + fk["th_ds"][0] @ THUMB_TIP
    center = (tip["index"] + tip["middle"]) / 2
    palm_offset = np.array([-center[0], -center[1], 0.0])          # put the two fingertips over the board center
    lowest = min(tip["index"][2], tip["middle"][2])
    deck_top = (make_board.WHEEL_R + make_board.STACK + make_board.T) * scale
    wrist_z = deck_top + CLEARANCE * scale - lowest

    print("start pose, fingertip positions relative to the board center (mm):")
    for k, v in tip.items():
        p = v + palm_offset + np.array([0, 0, wrist_z])
        print(f"  {k:6s} x {p[0] * 1000:7.1f}  y {p[1] * 1000:7.1f}  z {p[2] * 1000:7.1f}")
    for k in ("ring", "thumb"):
        h = (tip[k][2] - lowest) * 1000
        if h < 15:
            print(f"  WARNING: {k} tip is only {h:.0f} mm above the skating fingertips; adjust HELD")

    # ---- board + park at this scale ----
    make_board.generate(scale, name="board_leap.xml", out=out)
    make_park.generate(scale, name="park_leap.xml", write_scene=False)

    # ---- assemble scene ----
    for floor, include_park, fname in (("grid", False, "leap_scene.xml"), ("concrete", True, "leap_park_scene.xml")):
        root = ET.fromstring(SCENE.replace("FLOOR_MAT", floor).replace("WRIST_Z", f"{wrist_z:.5f}"))
        # includes go right after <default>
        idx = list(root).index(root.find("default")) + 1
        root.insert(idx, ET.Element("include", file="board_leap.xml"))
        if include_park:
            root.insert(idx + 1, ET.Element("include", file="park_leap.xml"))

        # LEAP meshes + materials, with paths pointing into leap_hand/assets
        asset = root.find("asset")
        mesh_dir = Path(leap_xml).parent / leap.find("compiler").get("meshdir", "")
        for el in leap.find("asset"):
            el = copy.deepcopy(el)
            if el.tag == "mesh":
                el.set("file", (mesh_dir / el.get("file")).as_posix())
            asset.append(el)

        # LEAP defaults, wrapped in a "leap" class so they don't leak onto the board and park
        leap_default = ET.SubElement(root.find("default"), "default", {"class": "leap"})
        for el in leap.find("default"):
            leap_default.append(copy.deepcopy(el))

        # the hand itself, hung under the floating wrist
        hand = copy.deepcopy(palm)
        hand.set("pos", " ".join(f"{v:.5f}" for v in palm_offset))
        hand.set("quat", " ".join(f"{v:.6f}" for v in mat_to_quat(R_WORLD_PALM)))
        hand.set("childclass", "leap")
        for b in hand.iter("body"):
            b.set("gravcomp", "1")
        for bname, sname in (("if_ds", "index_tip_site"), ("mf_ds", "middle_tip_site")):
            body = next(b for b in hand.iter("body") if b.get("name") == bname)
            ET.SubElement(body, "site", name=sname, pos=" ".join(map(str, FINGER_TIP)), size="0.003",
                          rgba="1 0.2 0.2 1" if sname.startswith("index") else "0.2 0.4 1 1")
        next(b for b in root.find("worldbody").iter("body") if b.get("name") == "wrist").append(hand)

        root.append(copy.deepcopy(leap.find("contact")))
        act = root.find("actuator")
        for el in leap.find("actuator"):
            act.append(copy.deepcopy(el))

        ET.indent(root, space="  ")
        (out / fname).write_text(f"<!-- generated by build_leap_scene.py (scale {scale}) -->\n" + ET.tostring(root, encoding="unicode") + "\n")
        print("wrote", fname)

    # ---- config the env reads ----
    cfg = {
        "scale": scale,
        "scenes": {"flat": "leap_scene.xml", "park": "leap_park_scene.xml"},
        "wrist": ["wrist_x", "wrist_y", "wrist_z", "wrist_yaw"],
        "fingers": [f"{j}_act" for j in INIT],
        "init": {f"{j}_act": v for j, v in INIT.items()},
        "held": {f"{j}_act": v for j, v in HELD.items()},
        "tip_bodies": ["if_ds", "mf_ds"],
        "tip_sites": ["index_tip_site", "middle_tip_site"],
        "wrist_delta": [0.01 * scale, 0.005 * scale, 0.004 * scale, 0.08],
        "finger_delta": 0.1,
        "camera": "track_palm",
    }
    (out / "leap_config.json").write_text(json.dumps(cfg, indent=2))
    print("wrote leap_config.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--leap", default="leap_hand/right_hand.xml")
    p.add_argument("--scale", type=float, default=1.5)
    args = p.parse_args()
    build(args.leap, args.scale)
