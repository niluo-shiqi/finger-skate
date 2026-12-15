"""
TricksEnv: thousands of LEAP hands learning skateboard tricks at once, on the GPU (MuJoCo Warp).

The idea: we never tell the hand what to do. Each trick is a short script for the BOARD
(how high, how much spin, how much flip, how much nose-up, as a function of time), and the reward is
"how well does the board follow its script". The hand has to work out how to make that happen.

Rules that keep it honest:
  - only fingertips may touch the board, and only its top side (no carrying it by the edges)
  - finger motors have the real servo's torque limit
  - a trick only counts (`success`) if it got enough height/rotation AND landed on 4 wheels AND
    the fingers are back on the deck AND nothing illegal touched the board in the air

Frames: "heading frame" = world rotated by the direction we're skating. Both observations and the wrist
part of the actions live in it. (The level-2 env had world-frame wrist actions with board-frame
observations, so "push forward" silently changed meaning as soon as the board turned.)
"""
import json
import math
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

HERE = Path(__file__).parent
G = 9.81
SC = 1.5
REST_Z = 0.013275            # board height when rolling
WHEEL_R = 0.005625

# name: (apex height m, spin rad (+ = left), flip rad about the nose axis, pitch rad, duration s)
TRICKS = {
    "cruise":     dict(h=0.0),
    "manual":     dict(h=0.0, pitch=0.25, hold=1.5),      # roll on the back wheels only
    "nosemanual": dict(h=0.0, pitch=-0.25, hold=1.5),     # front wheels only
    "ollie":      dict(h=0.055),
    "shuvit":     dict(h=0.055, spin=math.pi),            # board spins 180 under the fingers
    "kickflip":   dict(h=0.075, flip=2 * math.pi),        # board does a barrel roll
    "heelflip":   dict(h=0.075, flip=-2 * math.pi),       # barrel roll the other way
    "grind":      dict(h=0.055, rail=1.0),                # ollie onto a rail, slide along it on the trucks, drop off the end
}
RAIL_GAP, RAIL_SIDE = -0.02, 0.045             # roll up NEXT to the rail (it's 4.5 cm to the left), pop when just past its start, hop on sideways
RAIL_LEN, RAIL_H, GRIND_V = 0.45, 0.022, 0.7   # must match build_trick_scene.py
Z_GRIND = RAIL_H - 0.0049                      # board height (above rolling height) when the hangers sit on the rail
NAMES = list(TRICKS)
T_POP = 0.50        # s from the trick command until the board should leave the ground
T_LAND = 0.35       # s after touchdown to get back under control
T_WIND = 0.07       # s the tail needs to snap down: the board pivots nose-up about the back axle...
POP_PITCH = 0.68     # ...until the tail smacks the floor at this angle (rad), and only then flies. This is what makes the script physically possible
STANCE = ((-0.012, 0.0), (-0.060, 0.0))   # where index and middle should stand before a pop: middle on the tail.
                                          # (found by brute-force search: from between the axles it can't pop legally)
AXLE = 0.0465       # board center to back axle (m)
Z_POP = AXLE * math.sin(POP_PITCH)


def qmat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def rotvec(R):
    """log of a small-ish rotation (< 180 deg per step)"""
    tr = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    ang = torch.acos(((tr - 1) / 2).clamp(-1, 1))
    ax = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    k = torch.where(ang > 1e-4, ang / (2 * torch.sin(ang).clamp(min=1e-4)), torch.full_like(ang, 0.5))
    return ax * k[:, None]


def rot2(v, c, s):
    """rotate xy of v by angle with cos c, sin s; z untouched"""
    out = v.clone()
    out[..., 0] = c * v[..., 0] - s * v[..., 1]
    out[..., 1] = s * v[..., 0] + c * v[..., 1]
    return out


SNAP = 0.3          # damping ratio of kicks hitting the floor: 1 = dead, lower = bouncier. Wood rebounds, that's the 'pop'.
                    # (an assumption, not a measurement of a real deck: see JOURNAL)
GRIP = 1.0          # fingertip <-> deck friction (the grip tape). Bare LEAP tip is 0.5


def load_model(scene="leap_trick_scene.xml", grip=None, twist=True, snap=None):
    m = mujoco.MjModel.from_xml_path(str(HERE / scene))
    for n in ("if_tip", "mf_tip"):
        g = m.geom(n).id
        m.geom_priority[g] = 2                      # the tip's numbers decide the fingertip contact, nobody else's
        m.geom_friction[g] = [GRIP if grip is None else grip, 0.005, 0.0001]
        m.geom_condim[g] = 4 if twist else 3        # 4 = a pad also resists twisting on the tape, not just sliding
        m.geom_solref[g], m.geom_solimp[g] = [0.005, 1.0], [0.95, 0.99, 0.0005, 0.5, 2]
    for n in ("tail", "nose"):
        g = m.geom(n).id
        m.geom_priority[g] = 1
        m.geom_solref[g] = [0.005, SNAP if snap is None else snap]
    m.opt.timestep = 0.001          # 2 ms blows the light board up now and then
    m.opt.iterations, m.opt.ls_iterations = 8, 20
    for i in range(m.njnt):         # a touch of extra rotor inertia, same reason
        n = m.joint(i).name
        if n.startswith("wheel_"):
            m.dof_armature[m.jnt_dofadr[i]] = 5e-7
        if n.startswith("truck_"):
            m.dof_armature[m.jnt_dofadr[i]] = 2e-6
    for n in ("wrist_x", "wrist_y", "wrist_z"):   # quicker arm: the old damping capped it at 1 m/s
        m.dof_damping[m.jnt_dofadr[m.joint(n).id]] = 20.0
        m.actuator_forcerange[m.actuator(n).id] = [-40, 40]
    return m


class TricksEnv:
    substeps = 10                   # 10 x 1 ms -> 100 Hz control (a flip only lasts ~0.25 s)
    dt = 0.01

    def __init__(self, n=4096, tricks=("ollie",), touch="full", vision="perfect", episode_s=8.0, seed=0,
                 scene="leap_trick_scene.xml", device="cuda", auto_command=True, midair=0.3, ready=0.4, gap=(0.4, 2.0), grip=None, twist=True):
        """tricks: which tricks get commanded (cruising in between).
        touch: "none" | "binary" | "full"   what the policy feels at its two fingertips
        vision: "perfect" | "poor"          poor = the policy's view of the board is 40 ms late and noisy"""
        wp.config.quiet = True
        wp.init()
        self.n, self.device, self.touch, self.vision = n, device, touch, vision
        self.auto_command = auto_command
        self.midair = midair if auto_command else 0.0      # share of episodes that start inside a trick...
        self.ready, self.gap_range = ready, gap              # ...and how many of those start on the ground in the pop stance
        self.max_steps = int(episode_s / self.dt)
        torch.manual_seed(seed)
        self.m = m = load_model(scene, grip, twist)
        cfg = json.loads((HERE / "leap_config.json").read_text())

        d = mujoco.MjData(m)
        for k, v in {**cfg["init"], **cfg["held"]}.items():
            a = m.actuator(k).id
            d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] = v
            d.ctrl[a] = v
        mujoco.mj_forward(m, d)
        self.mm = mjw.put_model(m)
        self.mm.opt.warn_overflow = 0
        self.dd = mjw.put_data(m, d, nworld=n, nconmax=48, njmax=200)
        with wp.ScopedCapture() as cap:
            for _ in range(self.substeps):
                mjw.step(self.mm, self.dd)
        self._step_graph = cap.graph
        with wp.ScopedCapture() as cap:
            mjw.kinematics(self.mm, self.dd)
        self._kin_graph = cap.graph

        t = lambda x: wp.to_torch(x)
        D = self.dd
        self.qpos, self.qvel, self.ctrl, self.sens = t(D.qpos), t(D.qvel), t(D.ctrl), t(D.sensordata)
        self.warm, self.xpos, self.sxpos, self.gxpos = t(D.qacc_warmstart), t(D.xpos), t(D.site_xpos), t(D.geom_xpos)
        self.mocap_pos, self.mocap_quat = t(D.mocap_pos), t(D.mocap_quat)
        self.qpos0 = torch.tensor(d.qpos, device=device, dtype=torch.float32)
        self.ctrl0 = torch.tensor(d.ctrl, device=device, dtype=torch.float32)

        ids = lambda x: torch.tensor(np.array(x), device=device, dtype=torch.long)
        names = cfg["wrist"] + cfg["fingers"]
        acts = [m.actuator(k).id for k in names]
        jn = [m.actuator_trnid[a, 0] for a in acts]
        self.aid, self.qa, self.va = ids(acts), ids(m.jnt_qposadr[jn]), ids(m.jnt_dofadr[jn])
        self.lo = torch.tensor(m.actuator_ctrlrange[acts, 0], device=device, dtype=torch.float32)
        self.hi = torch.tensor(m.actuator_ctrlrange[acts, 1], device=device, dtype=torch.float32)
        j = m.joint("board_free").id
        self.bq, self.bv = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        self.wrist_b = m.body("wrist").id
        self.tips = ids([m.site(s).id for s in cfg["tip_sites"]])
        self.wheels = ids([m.geom(f"wheel_{w}_col").id for w in ("front_l", "front_r", "back_l", "back_r")])
        self.trucks = ids([m.jnt_qposadr[m.joint(s).id] for s in ("truck_front", "truck_back")])
        self.sadr = {m.sensor(i).name: int(m.sensor_adr[i]) for i in range(m.nsensor)}
        self.scale = torch.tensor([0.012, 0.008, 0.010, 0.05] + [0.12] * 8, device=device)
        self.na = 12

        # trick scripts as tensors, indexed by trick id
        g = lambda k: torch.tensor([TRICKS[x].get(k, 0.0) for x in NAMES], device=device, dtype=torch.float32)
        self.H, self.SPIN, self.FLIP, self.PITCH, self.HOLD = g("h"), g("spin"), g("flip"), g("pitch"), g("hold")
        self.RISE = torch.sqrt(2 * (self.H - Z_POP).clamp(min=0) / G)  # leaves the ground at Z_POP, peaks at H
        self.TF = (self.RISE + torch.sqrt(2 * self.H / G)) * (self.H > 0)     # time in the air
        self.RAIL = g("rail")
        on = self.RISE + torch.sqrt(2 * (self.H - Z_GRIND).clamp(min=0) / G)
        self.TF = torch.where(self.RAIL > 0, on, self.TF)             # grind: "flight" ends when the trucks meet the rail
        self.TOTAL = torch.where(self.H > 0, T_POP + self.TF + T_LAND, T_POP + self.HOLD)
        self.TOTAL = self.TOTAL + self.RAIL * (RAIL_LEN / GRIND_V + 0.1)
        self.pool = ids([NAMES.index(k) for k in tricks])
        self.K = len(NAMES)

        z = lambda *s: torch.zeros(n, *s, device=device)
        self.target, self.last_a = z(12), z(12)
        self.trick, self.t, self.steps = z().long(), z(), z().long()
        self.v_cmd, self.w_cmd, self.gap = z(), z(), z()
        self.psi = z()                     # heading
        self.flipped = z()                 # 1 = riding with tail in front (after an odd number of shuvits)
        self.acc = z(3)                    # rotation since trick start, about the board's own axes
        self.Rprev = z(3, 3)
        self.maxz, self.dirty, self.manual_t, self.z0 = z(), z(), z(), z()
        self.last_done = z()               # success flag of the trick that just ended
        self.practice = z().bool()         # this trick started mid-air: don't count it
        self.relabel_pending = z().bool()
        self.was_ready = z().bool()
        self.rh, self.rn, self.rok = torch.zeros((), device=device), torch.zeros((), device=device), torch.zeros((), device=device)
        self.fixed_rail = None
        self.rail_xy, self.rail_psi, self.grind_t, self.off_t = z(2), z(), z(), z()
        self.rail_on = z().bool()
        self.best_roll, self.soft_fail = z(), z().bool()
        self.hist = z(6, 24)               # delayed board state for vision="poor"
        self.stats = {k: torch.zeros(self.K, device=device) for k in ("try", "ok", "height", "rot")}
        self.wheel_dof = {w: int(m.jnt_dofadr[m.joint(f"wheel_{w}").id]) for w in ("front_l", "front_r", "back_l", "back_r")}
        self.load_demos()
        self.reset_idx(torch.ones(n, dtype=torch.bool, device=device))
        wp.capture_launch(self._kin_graph)
        self._measure(first=torch.ones(n, dtype=torch.bool, device=device))
        obs, crit = self._obs()
        self.nobs, self.ncrit = obs.shape[1], crit.shape[1]
        self.obs, self.crit = obs, crit

    # ------------------------------------------------------------------ commands
    def u(self, k, lo, hi):
        return torch.rand(k, device=self.device) * (hi - lo) + lo

    def command(self, mask, trick):
        """start trick(s) now. mask: bool[n], trick: long[n] or int"""
        if isinstance(trick, int):
            trick = torch.full_like(self.trick, trick)
        self.trick = torch.where(mask, trick, self.trick)
        self.t = torch.where(mask, 0.0, self.t)
        self.acc = torch.where(mask[:, None], 0.0, self.acc)
        self.practice = self.practice & ~mask
        self.maxz = torch.where(mask, 0.0, self.maxz)
        self.dirty = torch.where(mask, 0.0, self.dirty)
        self.manual_t = torch.where(mask, 0.0, self.manual_t)
        self.best_roll = torch.where(mask, 0.0, self.best_roll)
        self.grind_t, self.off_t = torch.where(mask, 0.0, self.grind_t), torch.where(mask, 0.0, self.off_t)
        self.rail_on = self.rail_on & ~mask
        rail = mask & (self.RAIL[self.trick] > 0)
        self.v_cmd = torch.where(rail, GRIND_V, self.v_cmd)
        # far enough ahead that the pop happens just before it
        v = (self.qvel[:, self.bv:self.bv + 2] * torch.stack([torch.cos(self.psi), torch.sin(self.psi)], -1)).sum(-1)
        jit = torch.rand(self.n, 2, device=self.device) * 2 - 1
        self.place_rail(rail, T_POP * 0.5 * (v + GRIND_V) + RAIL_GAP + 0.015 * jit[:, 0], RAIL_SIDE + 0.008 * jit[:, 1])

    def _new_cruise(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        self.trick[mask] = 0
        self.t[mask] = 0.0
        self.gap[mask] = self.u(k, *self.gap_range)
        self.v_cmd[mask] = self.u(k, 0.0, 0.8)
        w = self.u(k, -1.5, 1.5)
        self.w_cmd[mask] = torch.where((torch.rand(k, device=self.device) < 0.4) | (self.v_cmd[mask] < 0.25), 0.0, w)

    def reset_idx(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        q = self.qpos0.repeat(k, 1)
        q[:, self.qa[4:]] += self.u((k, 8), -0.1, 0.1)
        q[:, self.bq:self.bq + 2] += self.u((k, 2), -0.004, 0.004)
        psi = self.u(k, -math.pi, math.pi)
        c, s = torch.cos(psi / 2), torch.sin(psi / 2)
        q[:, self.bq + 3:self.bq + 7] = torch.stack([c, 0 * c, 0 * c, s], -1)
        q[:, self.qa[3]] = psi
        self.qpos[mask] = q
        self._new_cruise(mask)
        v = torch.zeros(k, self.qvel.shape[1], device=self.device)
        speed = self.v_cmd[mask] * (torch.rand(k, device=self.device) < 0.7)      # often start already rolling
        vx, vy = speed * torch.cos(psi), speed * torch.sin(psi)
        v[:, self.bv], v[:, self.bv + 1] = vx, vy
        v[:, self.va[0]], v[:, self.va[1]] = vx, vy
        self.qvel[mask] = v
        self.warm[mask] = 0.0
        self.sens[mask] = 0.0
        self.ctrl[mask] = self.ctrl0
        self.target[mask] = q[:, self.qa]
        self.last_a[mask] = 0.0
        self.steps[mask] = 0
        self.psi[mask] = psi
        self.flipped[mask] = 0.0
        for x in (self.acc, self.maxz, self.dirty, self.manual_t):
            x[mask] = 0.0
        if self.tail_first > 0:                     # start some with the board turned around, as it is after a shuvit
            turn = mask & (torch.rand(self.n, device=self.device) < self.tail_first)
            w, x, y, z = self.qpos[turn, self.bq + 3:self.bq + 7].unbind(-1)
            self.qpos[turn, self.bq + 3:self.bq + 7] = torch.stack([-z, -y, x, w], -1)
            self.flipped[turn] = 1.0
        self.practice[mask] = False
        self.rail_on[mask] = False
        self._sync_rail()
        if self.auto_command and self.midair > 0:
            self._start_midair(mask & (torch.rand(self.n, device=self.device) < self.midair), psi_all=self.psi)

    def load_demos(self):
        """states along trick attempts found by search_demos.py: {trick: (qpos, qvel, target, t, flipped, acc, maxz)}"""
        self.demos = {}
        for nm in {NAMES[i] for i in self.pool.tolist()}:
            f = HERE / "demos" / f"{nm}.pt"
            if f.exists():
                self.demos[NAMES.index(nm)] = {k: v.to(self.device) for k, v in torch.load(f, weights_only=True).items()}

    def _start_demo(self, mask, pick):
        for i, D in self.demos.items():
            idx = (mask & (pick == i)).nonzero()[:, 0]
            k = len(idx)
            if k == 0:
                continue
            j = torch.randint(len(D["t"]), (k,), device=self.device)
            q, v, tg = D["qpos"][j].clone(), D["qvel"][j].clone(), D["target"][j].clone()
            psi = self.psi[idx]                                     # demos all head along +x: turn them to a random heading
            c, s = torch.cos(psi), torch.sin(psi)
            b, bv = self.bq, self.bv
            q[:, b:b + 3], v[:, bv:bv + 3] = rot2(q[:, b:b + 3], c, s), rot2(v[:, bv:bv + 3], c, s)
            ch, sh = torch.cos(psi / 2), torch.sin(psi / 2)
            w, x, y, z = q[:, b + 3:b + 7].unbind(-1)
            q[:, b + 3:b + 7] = torch.stack([ch * w - sh * z, ch * x - sh * y, ch * y + sh * x, ch * z + sh * w], -1)
            for arr, ad in ((q, self.qa), (v, self.va), (tg, torch.arange(4, device=self.device))):
                xy = torch.stack([arr[:, ad[0]], arr[:, ad[1]], torch.zeros_like(c)], -1)
                xy = rot2(xy, c, s)
                arr[:, ad[0]], arr[:, ad[1]] = xy[:, 0], xy[:, 1]
            q[:, self.qa[3]] += psi
            tg[:, 3] += psi
            # the demos start from standstill: add the rolling speed to everything
            sp = self.v_cmd[idx]
            for a0, a1 in ((bv, bv + 1), (int(self.va[0]), int(self.va[1]))):
                v[:, a0] += sp * c
                v[:, a1] += sp * s
            for wn in ("front_l", "front_r", "back_l", "back_r"):
                v[:, self.wheel_dof[wn]] += sp / WHEEL_R * (1 - 2 * D["flipped"][j])
            m1 = torch.zeros_like(mask)
            m1[idx] = True
            self.command(m1, int(i))
            self.w_cmd[idx] = 0.0
            self.qpos[idx], self.qvel[idx], self.target[idx] = q, v, tg
            self.t[idx], self.flipped[idx], self.acc[idx], self.maxz[idx] = D["t"][j], D["flipped"][j], D["acc"][j], D["maxz"][j]
            self.relabel_pending[idx] = D["pending"][j]
            self.practice[idx] = True
            self.best_roll[idx] = (self.acc[idx, 0] * torch.sign(self.FLIP[int(i)])).clamp(0, 2 * math.pi)
            self.was_ready[idx] = False

    def _start_midair(self, mask, psi_all):
        """drop some episodes into the middle of a trick, already on script, so landing can be learned before popping.
        These don't count in the success stats."""
        pick = self.pool[torch.randint(len(self.pool), (self.n,), device=self.device)]
        if self.demos:
            has = sum((pick == i) for i in self.demos) > 0
            demo = mask & has & (torch.rand(self.n, device=self.device) < 0.7)
            self._start_demo(demo, pick)
            mask = mask & ~demo
        mask = mask & (self.H[pick] > 0)
        k = int(mask.sum())
        if k == 0:
            return
        self.command(mask, pick)
        self.w_cmd[mask] = 0.0
        tr = self.trick[mask]
        t = T_POP - 0.04 + self.u(k, 0, 1) * (self.TF[tr] + 0.02)
        g = self.RAIL[tr] > 0
        onrail = g & (torch.rand(k, device=self.device) < 0.5)                  # half the grind practice starts already on the rail
        t = torch.where(onrail, T_POP + self.TF[tr] + self.u(k, 0.0, 0.5), t)
        z, spin, flip, pitch, _ = self.ref(tr, t)
        z2, spin2, flip2, pitch2, _ = self.ref(tr, t + 0.002)
        z, z2 = torch.where(onrail, Z_GRIND + 0.001, z), torch.where(onrail, Z_GRIND + 0.001, z2)
        pitch, pitch2 = torch.where(onrail, 0.0, pitch), torch.where(onrail, 0.0, pitch2)
        psi, sp = psi_all[mask], self.v_cmd[mask]
        yaw = psi + spin
        f = lambda x: (torch.cos(x / 2), torch.sin(x / 2))
        (cy, sy), (cp, sp_), (cr, sr) = f(yaw), f(-pitch), f(flip)
        quat = torch.stack([cy * cp * cr + sy * sp_ * sr, cy * cp * sr - sy * sp_ * cr,
                            cy * sp_ * cr + sy * cp * sr, sy * cp * cr - cy * sp_ * sr], -1)
        q, v = self.qpos[mask], self.qvel[mask]
        ready = torch.rand(k, device=self.device) < self.ready           # these start on the ground, standing in the pop stance
        t = torch.where(ready, T_POP - self.u(k, 0.10, 0.30), t)
        z, z2, spin, spin2, flip, flip2, pitch, pitch2 = [torch.where(ready, 0.0, x) for x in (z, z2, spin, spin2, flip, flip2, pitch, pitch2)]
        flat = torch.stack([torch.cos(psi / 2), 0 * psi, 0 * psi, torch.sin(psi / 2)], -1)
        quat = torch.where(ready[:, None], flat, quat)
        back = torch.where(ready, self.u(k, -0.042, -0.030), self.u(k, -0.04, 0.0))
        q[:, self.qa[0]] = back * torch.cos(psi)
        q[:, self.qa[1]] = back * torch.sin(psi)
        q[:, self.bq + 2] = REST_Z + z
        q[:, self.bq + 3:self.bq + 7] = quat
        q[:, self.qa[2]] = z * 1.1 + 0.004 + 0.03 * ((self.FLIP[tr] != 0) & ~ready)
        v[:, self.bv], v[:, self.bv + 1] = sp * torch.cos(psi), sp * torch.sin(psi)
        v[:, self.va[0]], v[:, self.va[1]] = sp * torch.cos(psi), sp * torch.sin(psi)
        vz = (z2 - z) / 0.002
        v[:, self.bv + 2] = vz
        v[:, self.va[2]] = vz
        v[:, self.bv + 3], v[:, self.bv + 4], v[:, self.bv + 5] = (flip2 - flip) / 0.002, -(pitch2 - pitch) / 0.002, (spin2 - spin) / 0.002
        self.qpos[mask], self.qvel[mask] = q, v
        self.target[mask] = q[:, self.qa]
        self.t[mask] = t
        dist = torch.zeros(self.n, device=self.device)
        dist[mask] = GRIND_V * (T_POP - t) + RAIL_GAP + self.u(k, -0.015, 0.015)
        side = RAIL_SIDE * (1 - ((self.t - T_POP) / 0.14).clamp(0, 1))
        self.place_rail(mask & (self.RAIL[self.trick] > 0), dist, side)
        past = (self.SPIN[tr] != 0) & (spin.abs() > math.pi / 2)
        self.relabel_pending[mask] = ~past
        self.flipped[mask] = past.float()
        sg = 1 - 2 * past.float()
        self.acc[mask] = torch.stack([flip * sg, 0 * flip, spin - past * self.SPIN[tr]], -1)
        self.maxz[mask] = torch.where(t > T_POP + self.RISE[tr], self.H[tr], torch.zeros_like(t))
        self.practice[mask] = True
        self.was_ready[mask] = ready
        self.best_roll[mask] = flip.abs()

    # ------------------------------------------------------------------ what's going on
    def place_rail(self, mask, dist, side=0.0):
        """put each masked world's rail so it starts `dist` m ahead of the board"""
        c, s = torch.cos(self.psi), torch.sin(self.psi)
        b = self.qpos[:, self.bq:self.bq + 2]
        mid = dist + RAIL_LEN / 2
        xy = torch.stack([b[:, 0] + c * mid - s * side, b[:, 1] + s * mid + c * side], -1)
        self.rail_xy = torch.where(mask[:, None], xy, self.rail_xy)
        self.rail_psi = torch.where(mask, self.psi, self.rail_psi)
        self.rail_on = self.rail_on | mask
        if self.fixed_rail is not None:          # the skatepark's rail is bolted down: the skater has to come to it
            self.rail_xy[:] = torch.tensor(self.fixed_rail, device=self.device)
            self.rail_psi[:] = 0.0
        self._sync_rail()

    def _sync_rail(self):
        self.mocap_pos[:, 0, :2] = self.rail_xy
        self.mocap_pos[:, 0, 2] = torch.where(self.rail_on | (self.fixed_rail is not None), 0.0, -1.0)
        z0 = torch.zeros_like(self.rail_psi)
        self.mocap_quat[:, 0] = torch.stack([torch.cos(self.rail_psi / 2), z0, z0, torch.sin(self.rail_psi / 2)], -1)

    def rail_rel(self):
        """board position along / across the rail, measured from where the rail starts"""
        d = self.qpos[:, self.bq:self.bq + 2] - self.rail_xy
        c, s = torch.cos(self.rail_psi), torch.sin(self.rail_psi)
        return c * d[:, 0] + s * d[:, 1] + RAIL_LEN / 2, -s * d[:, 0] + c * d[:, 1]

    def ref(self, k=None, t=None):
        """the board's script at the current time: height, spin, flip, pitch, airborne?"""
        k = self.trick if k is None else k
        t = self.t if t is None else t
        ta, tf, air = t - T_POP, self.TF[k].clamp(min=1e-3), self.H[k] > 0
        fly = air & (ta > 0) & (ta < tf)
        wind = POP_PITCH * ((ta + T_WIND) / T_WIND).clamp(0, 1) ** 2                       # tail snaps down...
        level = (1 - (ta / tf - 0.05) / 0.4).clamp(0, 1)                                   # ...and it levels out on the way up
        p_air = torch.where(ta < tf, wind * level, 0.0)
        z = torch.where(fly, self.H[k] - 0.5 * G * (ta - self.RISE[k]) ** 2, torch.where(air & (ta <= 0), AXLE * torch.sin(p_air), 0.0))
        if k is self.trick:                                                                # grind: sit on the rail, then fall off its end
            zg = (Z_GRIND - 0.5 * G * self.off_t ** 2).clamp(min=0)
            z = torch.where((self.RAIL[k] > 0) & (ta >= tf), zg, z)
        s = torch.where(air, ((ta / tf - 0.1) / 0.75).clamp(0, 1), 0.0)                    # rotate during the middle of the flight
        p = torch.where(self.HOLD[k] > 0, self.PITCH[k] * ((t - 0.1) / 0.25).clamp(0, 1), torch.where(air, p_air, 0.0))
        return z, self.SPIN[k] * s, self.FLIP[k] * s, p, fly

    def _measure(self, first=None):
        n = self.n
        bq = self.qpos[:, self.bq:self.bq + 7]
        R = qmat(bq[:, 3:] / bq[:, 3:].norm(dim=-1, keepdim=True).clamp(min=1e-6))
        if first is not None and first.any():
            self.Rprev[first] = R[first]
        rv = rotvec(self.Rprev.transpose(1, 2) @ R)
        sg = 1 - 2 * self.flipped
        # rotation is accumulated about the board's axes as the RIDER sees them (tail-first swaps x and y)
        self.acc += rv * torch.stack([sg, sg, torch.ones_like(sg)], -1)
        self.Rprev = R.clone()

        along, across = self.rail_rel()
        self.along, self.across = along, across
        grinding = self.rail_on & (self.trick > 0)
        self.rail_obs = torch.stack([along * 3, (along - RAIL_LEN) * 3, across * 20, torch.ones_like(along)], -1).clamp(-3, 3) * grinding[:, None]
        zr, spin, flip, pitch, fly = self.ref()
        self.ref_now = (zr, spin, flip, pitch, fly)
        # once the script is past 90 deg of a shuvit, the tail is the new nose. The board is symmetric, so just relabel
        half = (self.SPIN[self.trick] != 0) & (spin.abs() > math.pi / 2) & self.relabel_pending
        if half.any():
            self.flipped = torch.where(half, 1 - self.flipped, self.flipped)
            self.acc[half, 2] -= self.SPIN[self.trick[half]]     # measure the rest of the spin as "how far from the new nose"
            self.acc[half, :2] *= -1
            self.relabel_pending[half] = False
        self.spin_ref = torch.where(self._relabeled(), spin - self.SPIN[self.trick], spin)

        sg = 1 - 2 * self.flipped
        self.R = R * torch.stack([sg, sg, torch.ones_like(sg)], -1)[:, None, :]     # rider's board frame
        self.bpos = bq[:, :3]
        # How far has it flipped? Adding up small rotations is the only way to count full flips, but on a spinning,
        # nose-up board that sum picks up phantom roll. So for tricks without a flip, use the true lean angle
        # (unless it really did go all the way round).
        lean = torch.atan2(self.R[:, 2, 1], self.R[:, 2, 2])
        flips = (self.FLIP[self.trick] != 0) | (self.acc[:, 0].abs() > 4.5)
        self.roll_now = torch.where(flips, self.acc[:, 0], lean)
        yaw = torch.atan2(self.R[:, 1, 0], self.R[:, 0, 0])
        self.psi = torch.where(self.trick == 0, yaw, self.psi)                       # heading is frozen during a trick
        self.psi = torch.where(self.HOLD[self.trick] > 0, yaw, self.psi)
        c, s = torch.cos(self.psi), torch.sin(self.psi)
        self.c, self.s = c, s
        self.v_h = rot2(self.qvel[:, self.bv:self.bv + 3], c, -s)                    # board velocity, heading frame
        w_body = self.qvel[:, self.bv + 3:self.bv + 6]
        self.w_b = w_body * torch.stack([sg, sg, torch.ones_like(sg)], -1)
        self.w_yaw = (R @ w_body[:, :, None])[:, 2, 0]
        self.up = R[:, 2, 2]
        self.pitch = torch.asin(self.R[:, 2, 0].clamp(-1, 1))                        # + = nose up
        wz = self.gxpos[:, self.wheels, 2] - WHEEL_R
        self.clear = wz.min(-1).values
        tip = self.sxpos[:, self.tips] - self.bpos[:, None]
        self.tip_b = torch.einsum("nij,nki->nkj", self.R, tip)                       # fingertips in board frame

        S, a = self.sens, self.sadr
        f, nrm, pos, found = [], [], [], []
        for k in ("touch_index", "touch_middle"):
            b = a[k]
            found.append((S[:, b] > 0).float())
            f.append(S[:, b + 1:b + 4])
            pos.append(S[:, b + 4:b + 7])
            nrm.append(S[:, b + 7:b + 10])
        self.tip_found = torch.stack(found, 1)
        nrm, pos, f = torch.stack(nrm, 1), torch.stack(pos, 1), torch.stack(f, 1)
        top = (nrm * R[:, None, :, 2]).sum(-1) < -0.7
        self.on_top = self.tip_found * top
        self.force = f                                                                # normal + 2 friction, N
        self.cop = torch.einsum("nij,nki->nkj", self.R, pos - self.bpos[:, None]) * self.tip_found[..., None]
        ntip = (S[:, a["touch_index"]] + S[:, a["touch_middle"]])
        self.knuckle = (S[:, a["hand_board"]] - ntip > 0.5).float()
        self.side = (self.tip_found * ~top).sum(-1)                                   # fingertip on an edge / underside
        self.scrape = (S[:, a["gnd_deck"]] + S[:, a["gnd_tail"]] + S[:, a["gnd_nose"]] > 0).float()
        w0 = a["gnd_wheel_front_l"]
        self.wheel_dn = (S[:, w0:w0 + 4] > 0).float()
        self.on_rail = (S[:, a["rail_hanger_front"]] > 0).float() + (S[:, a["rail_hanger_back"]] > 0).float()
        self.hanger = (S[:, a["gnd_hanger_front"]] + S[:, a["gnd_hanger_back"]] > 0).float()

    def _relabeled(self):
        return (self.SPIN[self.trick] != 0) & ~self.relabel_pending

    # ------------------------------------------------------------------ observations
    def _obs(self):
        q, qd = self.qpos[:, self.qa], self.qvel[:, self.va]
        c, s = self.c, self.s
        zr, spin, flip, pitch, fly = self.ref_now
        dyaw = q[:, 3] - self.psi
        wrist = self.xpos[:, self.wrist_b] - self.bpos
        board = torch.cat([                                     # everything a camera would tell you about the board
            rot2(wrist, c, -s) * 10,
            self.R[:, 2],                                       # gravity direction in board frame
            (self.spin_ref - self.acc[:, 2])[:, None], (flip - self.roll_now)[:, None],
            (self.bpos[:, 2:] - REST_Z) * 20,
            self.v_h, self.w_b * 0.1,
            self.tip_b.flatten(1) * 15,
            self.qpos[:, self.trucks] * 3,
            (self.bpos[:, 2] - REST_Z - zr)[:, None] * 20,
        ], -1)                                                  # 3+3+2+1+3+3+6+2+1 = 24
        tgt = self.target - q
        tgt_xy = rot2(torch.cat([tgt[:, :2], tgt[:, :1] * 0], -1), c, -s)[:, :2]
        own = torch.cat([                                       # things the hand knows about itself + the command
            q[:, 4:], qd[:, 4:] * 0.1, rot2(qd[:, :3], c, -s), qd[:, 3:4] * 0.2,
            torch.sin(dyaw)[:, None], torch.cos(dyaw)[:, None], q[:, 2:3] * 10,
            tgt_xy * 20, tgt[:, 2:3] * 20, tgt[:, 3:],
            self.last_a,
            self.v_cmd[:, None], self.w_cmd[:, None],
            torch.nn.functional.one_hot(self.trick, self.K).float(),
            self.t[:, None] * (self.trick > 0)[:, None], zr[:, None] * 20, fly[:, None].float(), pitch[:, None] * 3,
            ((self.t - T_POP) * 5).clamp(-2, 2)[:, None] * (self.trick > 0)[:, None],
        ], -1)
        self.hist = torch.roll(self.hist, 1, 1)
        self.hist[:, 0] = board
        fresh = self.steps == 0
        if fresh.any():
            self.hist[fresh] = board[fresh][:, None]
        seen = board
        if self.vision == "poor":
            seen = self.hist[:, 4] + 0.05 * torch.randn_like(board)
        f = torch.sign(self.force) * torch.log1p(self.force.abs())
        feel = torch.cat([self.on_top, self.tip_found, f.flatten(1), self.cop.flatten(1) * 15], -1)   # 2+2+6+6
        if self.touch == "none":
            t = torch.zeros_like(feel)
        elif self.touch == "binary":
            t = torch.cat([torch.zeros_like(self.on_top), self.tip_found, torch.zeros(self.n, 12, device=self.device)], -1)
        else:
            t = feel
        obs = torch.cat([own, seen, t, self.rail_obs], -1)
        priv = torch.cat([board, feel, self.wheel_dn, self.scrape[:, None], self.clear[:, None] * 20,
                          self.maxz[:, None] * 20, self.dirty[:, None], (self.steps / self.max_steps)[:, None]], -1)
        crit = torch.cat([obs, priv], -1)
        return torch.nan_to_num(obs).clamp(-20, 20), torch.nan_to_num(crit).clamp(-20, 20)

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = action.clamp(-1, 1)
        q = self.qpos[:, self.qa]
        d = a * self.scale
        d = torch.cat([rot2(d[:, :3], self.c, self.s), d[:, 3:]], -1)      # wrist nudges are in the heading frame
        tgt = self.target + d
        lag = torch.tensor([0.08, 0.08, 0.08, 0.4], device=self.device)
        tgt[:, :4] = torch.maximum(torch.minimum(tgt[:, :4], q[:, :4] + lag), q[:, :4] - lag)
        self.target = torch.maximum(torch.minimum(tgt, self.hi), self.lo)
        self.ctrl[:, self.aid] = self.target
        wp.capture_launch(self._step_graph)

        blown = ~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1) \
            | (self.qvel[:, self.bv:self.bv + 3].abs().amax(1) > 12)
        if blown.any():
            self.reset_idx(blown)
            wp.capture_launch(self._kin_graph)

        self.steps += 1
        self.t += self.dt
        self._measure(first=blown)
        r, terms = self._reward(a)
        r = torch.where(blown, 0.0, r)

        # trick finished? judge it
        active = self.trick > 0
        over = active & (self.t >= self.TOTAL[self.trick])
        ok = self._success()
        bonus = torch.where(over & ok, 15.0, 0.0)
        r = r + bonus
        self.rail_on = self.rail_on & ~over
        self.last_done = torch.where(over, ok.float() * 2 - 1, 0.0)       # +1 landed, -1 missed, 0 nothing
        count = (over & ~self.practice).float()
        self.stats["try"].index_add_(0, self.trick, count)
        self.stats["ok"].index_add_(0, self.trick, count * ok)
        self.stats["height"].index_add_(0, self.trick, count * self.maxz)
        self.stats["rot"].index_add_(0, self.trick, count * self._rot_done())
        rd = self.practice & self.was_ready & over
        self.rh += (rd * self.maxz).sum()
        self.rn += rd.sum()
        self.rok += (rd & ok).sum()

        # whichever end now points where we're heading is the nose (matters when a shuvit didn't make it around)
        backwards = over & ((self.R[:, 0, 0] * self.c + self.R[:, 1, 0] * self.s) < 0)
        self.flipped = torch.where(backwards, 1 - self.flipped, self.flipped)

        flipping = (self.FLIP[self.trick] != 0) & (self.t > T_POP - 0.1)
        far = (self.tip_b.mean(1).norm(dim=-1) > 0.16)
        bail = ((self.up < 0.3) & ~flipping) | far | (flipping & over & (self.up < 0.5))
        fail = bail & ~blown
        self.soft_fail = fail & (self.FLIP[self.trick] != 0)          # falling off while learning to flip is forgiven (see train_tricks)
        self.stats["try"].index_add_(0, self.trick, (fail & active & ~over & ~self.practice).float())   # bailing mid-trick = failed try
        r = torch.where(fail, r - 5.0, r)
        timeout = (self.steps >= self.max_steps) & ~fail
        done = fail | blown | timeout

        self.final_crit = None
        if timeout.any():
            self.final_crit = self._obs()[1]
            self.hist = torch.roll(self.hist, -1, 1)

        if self.auto_command:
            self._new_cruise(over & ~done)
            start = (self.trick == 0) & (self.t >= self.gap) & ~done & ~over
            if start.any():
                pick = self.pool[torch.randint(len(self.pool), (self.n,), device=self.device)]
                self.command(start, pick)
                # straight line during tricks
                self.w_cmd = torch.where(start, 0.0, self.w_cmd)
                if self.hold_turn > 0:              # ...except manuals, which should be steerable
                    self.w_cmd = torch.where(start & (self.HOLD[self.trick] > 0), (torch.rand(self.n, device=self.device) * 2 - 1) * self.hold_turn, self.w_cmd)
                self.relabel_pending[start] = True
        else:
            self.trick = torch.where(over, 0, self.trick)
            self.t = torch.where(over, 0.0, self.t)

        if done.any():
            self.reset_idx(done)
            wp.capture_launch(self._kin_graph)
        self.last_a = torch.where(done[:, None], 0.0, a)
        if done.any() or self.auto_command:
            acc = self.acc.clone()
            self._measure(first=done)
            self.acc = torch.where(done[:, None], torch.zeros_like(acc), acc)
        self.obs, self.crit = self._obs()
        return self.obs, self.crit, r, done, timeout, terms

    def start(self, mask, name):
        """manual control, for showreels"""
        self.command(mask, NAMES.index(name))
        self.relabel_pending[mask] = True

    def _rot_done(self):
        k = self.trick
        yaw_total = self.acc[:, 2] + torch.where(self._relabeled(), self.SPIN[k], 0.0)
        return torch.where(self.FLIP[k] != 0, self.acc[:, 0].abs(), yaw_total.abs())

    def _success(self):
        k = self.trick
        landed = (self.wheel_dn.sum(-1) >= 3) & (self.up > 0.95) & (self.on_top.sum(-1) >= 1) & (self.scrape < 0.5)
        rot = ((self.roll_now - self.FLIP[k]).abs() < torch.where(self.FLIP[k] != 0, 0.8, 0.5)) & ((self.acc[:, 2] - self.spin_ref).abs() < 0.5)
        air = (self.maxz > 0.45 * self.H[k]) & (self.dirty < 3)
        air = air & ((self.RAIL[k] == 0) | (self.grind_t > 0.25))                # a grind needs 1/4 s with both trucks on the rail
        manual = (self.manual_t > 0.75 * self.HOLD[k])
        return torch.where(self.HOLD[k] > 0, manual & (self.up > 0.8), landed & rot & air)

    def _reward(self, a):
        k = self.trick
        zr, spin, flip, pitch, fly = self.ref_now
        hold = self.HOLD[k] > 0
        trick = (k > 0) & ~hold
        e = lambda x, s: torch.exp(-(x / s) ** 2)
        riding = self.on_top.mean(-1)
        v_err, w_err = self.v_h[:, 0] - self.v_cmd, self.w_yaw - self.w_cmd
        near = e(self.tip_b[..., 2].clamp(min=0) - 0.0, 0.05).mean(-1)                # fingers close to the deck
        over = e((self.tip_b[..., 0].abs() - 0.055).clamp(min=0), 0.02).mean(-1) * e(self.tip_b[..., 1].abs().clamp(min=0.015) - 0.015, 0.015).mean(-1)

        roll = 0.7 * e(v_err, 0.12) + 0.3 * e(v_err, 0.5)
        turn = 0.7 * e(w_err, 0.3) + 0.3 * e(w_err, 1.2)
        wheels4 = self.wheel_dn.mean(-1)
        side_slip = self.v_h[:, 1].abs()

        # --- cruising
        r_cruise = (1.5 * roll + 1.5 * turn) * (0.2 + 0.8 * riding) + 0.5 * wheels4 + 0.5 * riding - 1.0 * side_slip

        # --- manual: hold the pitch, one axle up, keep rolling
        sgn = torch.sign(self.PITCH[k])
        front, back = self.wheel_dn[:, :2].amax(-1), self.wheel_dn[:, 2:].amax(-1)
        ff = self.flipped > 0.5
        nose_dn, tail_dn = torch.where(ff, back, front), torch.where(ff, front, back)
        want_dn, want_up = torch.where(sgn > 0, tail_dn, nose_dn), torch.where(sgn > 0, nose_dn, tail_dn)
        holding = ((want_dn > 0.5) & (want_up < 0.5) & (self.scrape < 0.5) & (self.t > 0.3)).float() * hold
        self.manual_t += holding * self.dt
        r_man = 2.0 * e(self.pitch - pitch, 0.12) + 1.5 * holding + 0.8 * roll + 0.4 * turn + 0.4 * riding - 0.5 * self.scrape

        # --- air tricks: follow the script
        ez = (self.bpos[:, 2] - REST_Z) - zr
        r_z = 0.6 * e(ez, 0.012) + 0.4 * e(ez, 0.04)
        rot_err = torch.sqrt((self.roll_now - flip) ** 2 + (self.acc[:, 2] - self.spin_ref) ** 2)
        r_rot = torch.where(self.FLIP[k] != 0, 0.4 * e(rot_err, 0.8) + 0.6 * (1 - rot_err / 6.3).clamp(0, 1),
                            0.5 * e(rot_err, 0.5) + 0.5 * e(rot_err, 2.0))
        turns = (self.FLIP[k] != 0) | (self.SPIN[k] != 0)
        only_if = torch.where(turns, 0.25 + 0.75 * r_rot ** 2, 1.0)       # no flip, no height money (it was doing plain ollies)
        airborne = (self.wheel_dn.sum(-1) == 0) & (self.scrape < 0.5) & (self.clear > 0.002)
        illegal = self.knuckle + self.side * torch.where(self.FLIP[k] != 0, (self.tip_found.sum(-1) > 1.5).float(), 1.0)
        self.dirty += (illegal > 0) * airborne * trick
        newz = torch.maximum(self.maxz, torch.where(airborne & trick, self.clear, 0.0))
        # flips: every new millimetre of air is worth 4 points (the heelflip got lazy: perfect, but only 28 mm up)
        rise = (newz.clamp(max=0.06) - self.maxz.clamp(max=0.06)) * 4000 * (self.FLIP[k] != 0)
        self.maxz = newz
        st = torch.tensor(STANCE, device=self.device)
        stance = e((self.tip_b[..., :2] - st).norm(dim=-1), 0.012) * 0.6 + e((self.tip_b[..., :2] - st).norm(dim=-1), 0.04) * 0.4
        stance = torch.where(self.t < T_POP, stance.mean(-1) * (0.3 + 0.7 * riding), 0.0)
        # Standing still must not pay (it used to earn 6/step, so the hand sensibly refused to jump):
        #   before: only foot placement counts.  flight: big money.  after: landing only pays if it actually flew.
        flight = ((self.t > T_POP - T_WIND) & (self.t < T_POP + self.TF[k] + 0.03)).float()
        flew = (self.maxz / (0.5 * self.H[k]).clamp(min=0.01)).clamp(0, 1)
        early = (self.t > T_POP - T_WIND) & (self.t < T_POP + 0.5 * self.TF[k])
        e_pitch = torch.where(early, e(self.pitch - pitch, 0.6), e(self.pitch - pitch, 0.25))     # nose-up is how you pop: be relaxed about it
        z_next = self.ref(k, self.t + 0.5 * self.dt)[0]
        z_prev = self.ref(k, self.t - 0.5 * self.dt)[0]
        e_vz = e(self.v_h[:, 2] - (z_next - z_prev) / self.dt, 0.4)                                # momentum is what makes a pop a pop
        # The rider has to jump too. Without this it learned a perfect wind-up and then kept standing on the tail.
        # (flips need extra room under the fingers for the board to turn over)
        tip_z = self.sxpos[:, self.tips, 2]
        room = 0.010 + 0.022 * (self.FLIP[k] != 0) * torch.sin(((self.t - T_POP) / self.TF[k].clamp(min=1e-3)).clamp(0, 1) * math.pi)
        e_tip = tip_z - (REST_Z + zr + room)[:, None]
        jump = (0.5 * e(e_tip, 0.012) + 0.5 * e(e_tip, 0.04)).mean(-1) * (self.t > T_POP)
        prep = 2.5 * stance + 0.3 * roll + 0.3 * wheels4
        fly_r = only_if * (2.0 * jump + 3.0 * e_vz + 4.0 * r_z + 2.0 * e_pitch + 4.0 * airborne * (self.clear / self.H[k].clamp(min=0.01)).clamp(0, 1)
                 + 4.0 * r_rot * torch.where(turns, 2.0 * flew, 0.7 * flew) + 0.5 * roll + 0.5 * near * over)
        # the catch: fingers back over the bolts once the board is past halfway round
        bolts = torch.tensor([[0.03, 0.0], [-0.04, 0.0]], device=self.device)
        d = self.sxpos[:, self.tips] - self.bpos[:, None]
        flat = torch.stack([self.c[:, None] * d[..., 0] + self.s[:, None] * d[..., 1], -self.s[:, None] * d[..., 0] + self.c[:, None] * d[..., 1]], -1)
        off = (flat - bolts).norm(dim=-1)
        # once the board is nearly round, height counts too: hovering nicely 8 cm above the bolts is not a catch
        gap = d[..., 2] - 0.010
        late = (self.t > T_POP + 0.75 * self.TF[k])[:, None]
        off = torch.where(late, torch.sqrt(off ** 2 + gap ** 2), off)
        above = (d[..., 2] > 0).float()
        catch = ((0.4 * e(off, 0.02) + 0.3 * e(off, 0.05) + 0.3 * torch.exp(-off / 0.08)) * (0.3 + 0.7 * above)).mean(-1) * (self.t > T_POP + 0.4 * self.TF[k]) * (self.FLIP[k] != 0)
        # flips: pay for every new radian of roll in the right direction (25 per rad), so a tiny accidental flick is already worth something
        prog = (self.roll_now * torch.sign(self.FLIP[k])).clamp(0, 2 * math.pi) * (self.FLIP[k] != 0) * (self.t > T_POP - T_WIND)
        gain = (prog - self.best_roll).clamp(0, 1.0) * (self.dirty < 3)
        self.best_roll = torch.maximum(self.best_roll, prog)
        land = only_if ** 2 * (1.0 * r_rot + torch.where(self.FLIP[k] != 0, 5.0, 1.5) * riding + 1.0 * wheels4 + 0.5 * e_pitch + 0.5 * roll + 0.5 * near * over) * flew
        r_air = torch.where(flight > 0, fly_r, torch.where(self.t < T_POP, prep, land)) + 25.0 * gain + rise + 4.0 * catch * (0.2 + 0.8 * self.best_roll / (2 * math.pi))
        # --- grind: after the pop, sit on the rail with both trucks and keep sliding; then land like any other trick
        rail = self.RAIL[k] > 0
        past = self.along > RAIL_LEN - 0.02
        self.off_t = torch.where(rail & past & (self.t > T_POP), self.off_t + self.dt, self.off_t)
        locked = (self.on_rail > 1.5) & (self.wheel_dn.sum(-1) == 0)
        sliding = self.v_h[:, 0] > 0.2                     # parking on the rail is not a grind (it tried)
        self.grind_t = self.grind_t + self.dt * (locked & rail & sliding)
        e_y = 0.5 * e(self.across, 0.005) + 0.5 * e(self.across, 0.02)
        r_rail = (0.1 + 0.9 * (self.v_h[:, 0] / 0.5).clamp(0, 1)) * (5.0 * locked + 1.0 * (self.on_rail > 0.5) + 2.0 * r_z + 1.0 * e_y + 1.0 * roll + 1.0 * riding + 0.5 * e_pitch + 1.0 * e(rot_err, 0.3))
        r_air = torch.where(rail & (self.t > T_POP + self.TF[k]) & ~past, r_rail, r_air)
        r_air = torch.where(rail & past, land * (self.grind_t / 0.25).clamp(0, 1), r_air)
        r_air = r_air + torch.where(rail & (self.t > T_POP) & (self.t < T_POP + self.TF[k]), 3.0 * e_y, 0.0)

        r = torch.where(trick, r_air, torch.where(hold, r_man - 1.0, r_cruise - 2.0))     # offsets: less to lose = braver
        r = r - 1.0 * self.knuckle - 0.5 * self.side * (self.FLIP[k] == 0) - 0.02 * (a ** 2).sum(-1) \
            - 0.02 * ((a - self.last_a) ** 2).sum(-1) - 0.5 * self.dirty.clamp(max=1) * trick
        terms = dict(roll_err=v_err.abs()[k == 0].mean(), turn_err=w_err.abs()[(k == 0) & (self.w_cmd != 0)].mean(),
                     riding=riding.mean(), knuckle=self.knuckle.mean(), side=self.side.mean())
        return r, terms

    tail_first = 0.0         # share of episodes that start rolling tail-first
    hold_turn = 0.0          # ask for turns up to this [rad/s] during manuals
    one_hot_at = 49          # where the trick name starts in the observation

    def obs_inserts(self, old_nobs):
        """(position, count) of inputs added since a checkpoint with old_nobs inputs: one more trick name, then 4 rail numbers at the end"""
        if old_nobs == self.nobs:
            return []
        one_hot_end = 8 + 8 + 3 + 1 + 2 + 1 + 2 + 1 + 9 + 12 + 2 + self.K - 1
        return [(one_hot_end, 1), (self.nobs - 4, 4)]

    def pop_stats(self):
        out = {}
        for i, nm in enumerate(NAMES):
            n = self.stats["try"][i].item()
            if n > 0:
                out[nm] = dict(n=int(n), success=self.stats["ok"][i].item() / n,
                               height_mm=1000 * self.stats["height"][i].item() / n, rot=self.stats["rot"][i].item() / n)
        if self.rn > 0:          # tries that started standing in the pop stance
            out["from_stance"] = dict(n=int(self.rn), success=(self.rok / self.rn).item(), height_mm=1000 * (self.rh / self.rn).item(), rot=0.0)
        for v in [*self.stats.values(), self.rh, self.rn, self.rok]:
            v.zero_()
        return out


if __name__ == "__main__":
    import time
    env = TricksEnv(1024, tricks=NAMES[1:])
    print("obs", env.nobs, "critic", env.ncrit)
    t0 = time.time()
    for i in range(300):
        o, c, r, d, to, terms = env.step(torch.randn(env.n, 12, device="cuda") * 0.5)
    print(f"{300 * env.n / (time.time() - t0):,.0f} steps/s; reward {r.mean():.2f}; done {d.float().mean():.4f}; nan {torch.isnan(o).any().item()}")
    print({k: round(float(v), 3) for k, v in terms.items()})
    print(env.pop_stats())
