"""
Turn leap_scene.xml into a scene for learning tricks on the GPU (MuJoCo Warp).

    skate_gpu/Scripts/python build_trick_scene.py      # writes leap_trick_scene.xml

What changes compared to leap_scene.xml:
  - collision masks: the hand touches the board and floor, index and middle touch each other,
    but the rest of the hand doesn't check itself (lots of wasted contact pairs otherwise)
  - finger motors are limited to 0.95 N*m, the stall torque of LEAP's XC330 servos. The original
    scene had no limit, and unlimited motors would make every pop a cheat
  - contact sensors: per-fingertip force / position / normal (the tactile signal),
    plus counters for "any hand part on the board", "board on ground", etc.
  - wider wrist range so it can skate in circles
"""
import argparse

import mujoco
import numpy as np

GROUND, BOARD, HAND, INDEX = 1, 2, 4, 8      # collision bits
FINGER_TORQUE = 0.95
SOLREF, SOLIMP = [0.005, 1.0], [0.95, 0.99, 0.0005, 0.5, 2]   # stiff: default contacts let the 31 g board sink 2.6 mm

RAIL_LEN, RAIL_H = 0.45, 0.022               # meters

S = mujoco.mjtSensor
O = mujoco.mjtObj


def contact_sensor(spec, name, t1, n1, t2, n2, data, num=1, reduce="maxforce"):
    """data: list out of found, force, torque, dist, pos, normal, tangent"""
    bits = {"found": 0, "force": 1, "torque": 2, "dist": 3, "pos": 4, "normal": 5, "tangent": 6}
    red = {"none": 0, "mindist": 1, "maxforce": 2, "netforce": 3}[reduce]
    s = spec.add_sensor(name=name, type=S.mjSENS_CONTACT)
    s.objtype, s.objname, s.reftype, s.refname = t1, n1, t2, n2
    s.intprm[0] = sum(1 << bits[d] for d in data)
    s.intprm[1] = red
    s.intprm[2] = num
    return s


def build(src="leap_scene.xml", dst="leap_trick_scene.xml", extra=None):
    spec = mujoco.MjSpec.from_file(src)
    spec.modelname = "leap_tricks"
    spec.option.timestep = 0.002

    def under(b):
        out = [b]
        for c in b.bodies:
            out += under(c)
        return out

    for b in under(spec.body("board")):
        for g in b.geoms:
            if g.contype:
                g.contype, g.conaffinity = BOARD, GROUND | HAND
                g.solref, g.solimp = SOLREF, SOLIMP
    for b in under(spec.body("wrist")):
        for g in b.geoms:
            if not g.contype:
                continue
            low = b.name.endswith(("_ds", "_md"))          # only finger ends can reach the floor
            g.contype = HAND
            g.conaffinity = BOARD | (GROUND if low else 0)
            if b.name in ("if_ds", "if_md"):
                g.contype = HAND | INDEX
            if b.name in ("mf_ds", "mf_md"):
                g.conaffinity |= INDEX
    for g in spec.worldbody.geoms:
        g.contype, g.conaffinity = GROUND, BOARD | HAND
        g.solref, g.solimp = SOLREF, SOLIMP

    for a in spec.actuators:
        if a.name.endswith("_act"):
            a.forcelimited = True
            a.forcerange = [-FINGER_TORQUE, FINGER_TORQUE]
    for n, lo, hi in (("wrist_x", -40, 40), ("wrist_y", -40, 40), ("wrist_z", -0.12, 0.3)):
        spec.joint(n).range = [lo, hi]
        spec.actuator(n).ctrlrange = [lo, hi]
    spec.actuator("wrist_yaw").ctrlrange = [-60, 60]

    for f, tip in (("index", "if_tip"), ("middle", "mf_tip")):
        contact_sensor(spec, f"touch_{f}", O.mjOBJ_GEOM, tip, O.mjOBJ_XBODY, "board", ["found", "force", "pos", "normal"])
    contact_sensor(spec, "hand_board", O.mjOBJ_XBODY, "wrist", O.mjOBJ_XBODY, "board", ["found"], reduce="none")
    for g in ("deck", "tail", "nose", "hanger_front", "hanger_back"):
        contact_sensor(spec, f"gnd_{g}", O.mjOBJ_GEOM, g, O.mjOBJ_BODY, "world", ["found"])
    for w in ("front_l", "front_r", "back_l", "back_r"):
        contact_sensor(spec, f"gnd_wheel_{w}", O.mjOBJ_GEOM, f"wheel_{w}_col", O.mjOBJ_BODY, "world", ["found"])

    # a grind rail every world can move around on its own (mocap). Parked underground until a grind is called.
    # Thin enough that the wheels hang down on both sides and the trucks' hangers slide on top (a 50-50).
    rail = spec.worldbody.add_body(name="rail", mocap=True, pos=[0, 0, -1])
    L, H = RAIL_LEN / 2, RAIL_H
    col = dict(contype=GROUND, conaffinity=BOARD | HAND, solref=SOLREF, solimp=SOLIMP)
    rail.add_geom(name="rail_bar", type=mujoco.mjtGeom.mjGEOM_BOX, size=[L, 0.007, 0.002], pos=[0, 0, H - 0.002],
                  friction=[0.08, 0.005, 0.0001], priority=1, rgba=[0.95, 0.75, 0.1, 1], **col)
    for x in (-L + 0.03, 0, L - 0.03):
        rail.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.002, 0.005, H / 2 - 0.002], pos=[x, 0, H / 2 - 0.002],
                      rgba=[0.3, 0.3, 0.33, 1], contype=0, conaffinity=0)
    for g in ("hanger_front", "hanger_back"):
        contact_sensor(spec, f"rail_{g}", O.mjOBJ_GEOM, g, O.mjOBJ_GEOM, "rail_bar", ["found"])

    if extra:
        extra(spec)
    m = spec.compile()
    with open(dst, "w") as f:
        f.write(spec.to_xml())
    print(f"wrote {dst}: {m.nbody} bodies, {m.nv} dofs, {m.ngeom} geoms, {m.nsensordata} sensor values")
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="leap_scene.xml")
    p.add_argument("--dst", default="leap_trick_scene.xml")
    a = p.parse_args()
    m = build(a.src, a.dst)

    # check it settles and the sensors agree with what we can see
    m = mujoco.MjModel.from_xml_path(a.dst)
    d = mujoco.MjData(m)
    import json
    cfg = json.load(open("leap_config.json"))
    for k, v in {**cfg["init"], **cfg["held"]}.items():
        j = m.actuator(k).trnid[0]
        d.qpos[m.jnt_qposadr[j]] = v
        d.ctrl[m.actuator(k).id] = v
    d.ctrl[m.actuator("wrist_z").id] = -0.015         # press down a bit
    mujoco.mj_step(m, d, 500)
    for i in range(m.nsensor):
        a0 = m.sensor_adr[i]
        print(f"  {m.sensor(i).name:18s}", np.round(d.sensordata[a0:a0 + m.sensor_dim[i]], 3))
    print("board z", d.xpos[m.body("board").id], "total board mass (g)", 1000 * m.body_subtreemass[m.body("board").id])
