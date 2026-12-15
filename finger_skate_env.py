"""
FingerSkateEnv, level 1: push the board forward and ride along with it.

Works with two hands:
    hand="simple"   the original two capsule fingers (finger_skate.xml)
    hand="leap"     LEAP hand from MuJoCo Menagerie (run build_leap_scene.py first)
two grounds:
    park=False      flat (use this for training)
    park=True       the skatepark
and two tasks:
    task="push"     level 1: go forward (+x) while riding
    task="steer"    level 2: follow a random turn command (circles left/right, or straight) while riding

Sanity check (random actions, prints each reward term):
    python finger_skate_env.py
    python finger_skate_env.py --hand leap --task steer
"""
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

HERE = Path(__file__).parent  # scene files live next to this script

SIMPLE_HAND = {
    "scale": 1.0,
    "scenes": {"flat": "finger_skate.xml", "park": "park_scene.xml"},
    "wrist": ["wrist_x", "wrist_y", "wrist_z", "wrist_yaw"],
    "fingers": ["index_mcp", "index_pip", "index_dip", "middle_mcp", "middle_pip", "middle_dip"],
    "init": {"index_mcp": 0.0, "index_pip": 0.3, "index_dip": 0.2,
             "middle_mcp": 0.0, "middle_pip": 0.3, "middle_dip": 0.2},
    "held": {},
    "tip_bodies": ["index_dist", "middle_dist"],
    "tip_sites": ["index_tip_site", "middle_tip_site"],
    "wrist_delta": [0.01, 0.005, 0.004, 0.08],
    "finger_delta": 0.15,
    "camera": "track",
}


def load_hand(hand):
    if hand == "simple":
        return SIMPLE_HAND
    if hand == "leap":
        path = HERE / "leap_config.json"
        if not path.exists():
            raise FileNotFoundError("leap_config.json not found, run: python build_leap_scene.py")
        return json.loads(path.read_text())
    raise ValueError(f"unknown hand {hand!r}")


class FingerSkateEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    MAX_TURN = 1.5   # rad/s, the fastest turn command in the steer task

    def __init__(self, hand="simple", park=False, task="push", frame_skip=10, max_steps=500, render_mode=None):
        assert task in ("push", "steer")
        self.task = task
        self.cmd = 0.0                        # turn command (rad/s, + = left); always 0 in the push task
        self.cfg = cfg = load_hand(hand)
        self.model = mujoco.MjModel.from_xml_path(str(HERE / cfg["scenes"]["park" if park else "flat"]))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip          # 10 x 2 ms = 20 ms per policy step (50 Hz)
        self.max_steps = max_steps            # 500 steps = 10 s episodes
        self.render_mode = render_mode
        self.camera = cfg["camera"]
        self.sc = cfg["scale"]                # board size multiplier; distances in the reward scale with it
        self._renderer = None

        m = self.model
        self.board_bid = m.body("board").id
        self.wrist_bid = m.body("wrist").id
        board_jid = m.joint("board_free").id
        self.board_qadr = m.jnt_qposadr[board_jid]
        self.board_dadr = m.jnt_dofadr[board_jid]

        # the policy controls the wrist + the skating fingers; any "held" actuators keep a fixed pose
        self.ctrl_names = cfg["wrist"] + cfg["fingers"]
        self.ctrl_ids = np.array([m.actuator(n).id for n in self.ctrl_names])
        self.held_ids = np.array([m.actuator(n).id for n in cfg["held"]], dtype=int)
        self.held_vals = np.array(list(cfg["held"].values()))
        jid = lambda a: m.actuator_trnid[a, 0]
        self.ctrl_qadr = np.array([m.jnt_qposadr[jid(a)] for a in self.ctrl_ids])
        self.ctrl_dadr = np.array([m.jnt_dofadr[jid(a)] for a in self.ctrl_ids])
        self.held_qadr = np.array([m.jnt_qposadr[jid(a)] for a in self.held_ids], dtype=int)
        self.ctrl_lo = m.actuator_ctrlrange[self.ctrl_ids, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[self.ctrl_ids, 1].copy()
        self.n_ctrl = len(self.ctrl_ids)
        self.nw = len(cfg["wrist"])           # wrist controls: x, y, z slides (+ yaw); fingers come after

        self.tip_sids = [m.site(n).id for n in cfg["tip_sites"]]
        self.tip_bids = [m.body(n).id for n in cfg["tip_bodies"]]
        self.board_gids = {m.geom(n).id for n in ("deck", "tail", "nose")}
        self.truck_bids = [m.body("truck_front").id, m.body("truck_back").id]
        self.truck_qadr = [m.jnt_qposadr[m.joint(n).id] for n in ("truck_front", "truck_back")]
        self._vel6 = np.zeros(6)

        # action = how much to nudge each target per step (wrist in meters, fingers in radians)
        self.delta_scale = np.array(cfg["wrist_delta"] + [cfg["finger_delta"]] * len(cfg["fingers"]))
        self.init_finger_q = np.array([cfg["init"][n] for n in cfg["fingers"]])

        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_ctrl,), dtype=np.float32)
        self.target = np.zeros(self.n_ctrl)
        self.steps = 0
        obs_dim = self._get_obs().shape[0]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

    # ------------------------------------------------------------------
    def _board_contacts(self):
        """Which parts of the hand touch the board, and how.
        Returns (on_top, bad):
          on_top[k] = 1 if fingertip k is pressing DOWN on the top of the deck (riding). Our cheap 'tactile sensor'.
          bad = number of other hand-board contacts: knuckles, palm, or a fingertip on the side/edge of the board."""
        on_top = np.zeros(2)
        bad_bodies = set()
        gb = self.model.geom_bodyid
        root = self.model.body_rootid
        board_z = self.data.xmat[self.board_bid][[2, 5, 8]]
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 in self.board_gids:
                g, sign = c.geom2, 1.0      # contact normal points board -> finger
            elif c.geom2 in self.board_gids:
                g, sign = c.geom1, -1.0     # contact normal points finger -> board
            else:
                continue
            b = gb[g]
            if root[b] != self.wrist_bid:   # not the hand (e.g. the floor)
                continue
            # pressing on the top surface: the board pushes back along its own "up" direction
            from_top = sign * float(np.dot(c.frame[:3], board_z)) > 0.7
            if b in self.tip_bids and from_top:
                on_top[self.tip_bids.index(b)] = 1.0
            else:
                bad_bodies.add(b)
        return on_top, len(bad_bodies)

    def _tip_touch(self):
        return self._board_contacts()[0]

    def _get_obs(self):
        """Everything is expressed from the board's point of view (its own forward/left/up),
        so a board that has turned 90 degrees looks the same to the policy as one going straight."""
        d, nw = self.data, self.nw
        bpos = d.xpos[self.board_bid]
        R = d.xmat[self.board_bid].reshape(3, 3)          # board -> world rotation
        Rt = R.T                                          # world -> board
        q = d.qpos[self.ctrl_qadr]
        qd = d.qvel[self.ctrl_dadr]
        board_yaw = np.arctan2(R[1, 0], R[0, 0])
        if nw > 3:   # hand heading relative to board heading, as sin/cos so it wraps smoothly
            dyaw = q[3] - board_yaw
            hand_turn = [np.sin(dyaw), np.cos(dyaw), qd[3]]
        else:
            hand_turn = []
        return np.concatenate([
            q[nw:], qd[nw:],                                        # finger joint angles and speeds
            Rt @ (d.xpos[self.wrist_bid] - bpos) / self.sc,         # wrist position, in board frame
            Rt @ qd[:3],                                            # wrist velocity, in board frame
            hand_turn,                                              # how the hand is turned vs the board
            Rt @ np.array([0.0, 0.0, -1.0]),                        # gravity in board frame (tilt, without heading)
            Rt @ d.qvel[self.board_dadr:self.board_dadr + 3],       # board velocity, in board frame
            d.qvel[self.board_dadr + 3:self.board_dadr + 6],        # board spin (already in board frame)
            ((d.site_xpos[self.tip_sids] - bpos) @ R / self.sc).ravel(),  # fingertips, in board frame
            self._tip_touch(),                                      # fingertip pads on the deck?
            self.target - q,                                        # where the policy is steering each joint
            d.qpos[self.truck_qadr],                                # how far each truck is turned
            [self.cmd / self.MAX_TURN],                             # the turn command (0 when pushing)
        ]).astype(np.float32)

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)

        # small randomization so the policy can't memorize one exact start
        d.qpos[self.board_qadr + 0] += self.np_random.uniform(-0.005, 0.005) * self.sc
        d.qpos[self.board_qadr + 1] += self.np_random.uniform(-0.003, 0.003) * self.sc
        n_f = len(self.init_finger_q)
        d.qpos[self.ctrl_qadr[self.nw:]] = self.init_finger_q + self.np_random.uniform(-0.1, 0.1, size=n_f)
        if len(self.held_ids):
            d.qpos[self.held_qadr] = self.held_vals
            d.ctrl[self.held_ids] = self.held_vals

        self.target = d.qpos[self.ctrl_qadr].copy()
        d.ctrl[self.ctrl_ids] = self.target
        mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, nstep=100)   # let everything settle for 0.2 s

        if self.task == "steer":
            # 20% straight, otherwise a left or right turn of random tightness
            if self.np_random.random() < 0.2:
                self.cmd = 0.0
            else:
                self.cmd = float(self.np_random.choice([-1, 1]) * self.np_random.uniform(0.4, self.MAX_TURN))

        self.steps = 0
        self.start_x = d.xpos[self.board_bid][0]
        self.path_len = 0.0
        return self._get_obs(), {}

    def step(self, action):
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        # nudge targets, but don't let the wrist target run far ahead of the real wrist
        self.target += a * self.delta_scale
        wrist_q = d.qpos[self.ctrl_qadr[:3]]
        self.target[:3] = np.clip(self.target[:3], wrist_q - 0.03 * self.sc, wrist_q + 0.03 * self.sc)
        if self.nw > 3:   # same idea for the wrist turn
            yaw_q = d.qpos[self.ctrl_qadr[3]]
            self.target[3] = np.clip(self.target[3], yaw_q - 0.3, yaw_q + 0.3)
        self.target = np.clip(self.target, self.ctrl_lo, self.ctrl_hi)
        d.ctrl[self.ctrl_ids] = self.target
        mujoco.mj_step(m, d, nstep=self.frame_skip)
        self.steps += 1

        obs = self._get_obs()

        # ---------------- reward ----------------
        bpos = d.xpos[self.board_bid]
        vx = d.qvel[self.board_dadr] / self.sc         # board forward speed, in "board lengths" units
        up = d.xmat[self.board_bid][8]                # 1 = flat, 0 = on its side
        hand_dist = np.linalg.norm(d.xpos[self.wrist_bid][:2] - bpos[:2]) / self.sc
        on_top, bad_contacts = self._board_contacts()
        riding = on_top.mean()                         # 0, 0.5 or 1: how many fingertips are on top of the deck

        # LEAP's wrist sits off to the side of the board, so measure "riding" from the fingertips instead
        tips_center = d.site_xpos[self.tip_sids].mean(axis=0)
        ride_dist = np.linalg.norm(tips_center[:2] - bpos[:2]) / self.sc

        common = {
            "r_upright": -1.0 * (1.0 - up),                    # keep wheels down
            "r_ride": -2.0 * max(0.0, ride_dist - 0.03),       # fingertips stay over the board
            "r_touch": 0.1 * on_top.sum(),                     # finger pads on top of the deck
            "r_knuckles": -1.0 * bad_contacts,                 # no knuckles, palm, or pushing the board's edge
            "r_action": -0.01 * float(np.sum(a ** 2)),         # don't twitch
        }
        if self.task == "push":
            terms = {"r_forward": 5.0 * np.clip(vx, -0.5, 1.0) * riding, **common}  # go +x, only while riding
        else:
            bmat = d.xmat[self.board_bid].reshape(3, 3)
            v_world = d.qvel[self.board_dadr:self.board_dadr + 3]
            v_fwd = float(v_world @ bmat[:, 0]) / self.sc                         # speed along the board's own nose direction
            yaw_rate = float((bmat @ d.qvel[self.board_dadr + 3:self.board_dadr + 6])[2])   # how fast it's turning
            # skid: sideways speed of each truck relative to where its wheels point (wheels should roll, not slide)
            skid = 0.0
            for tb in self.truck_bids:
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, tb, self._vel6, 0)
                skid += abs(float(self._vel6[3:] @ d.xmat[tb].reshape(3, 3)[:, 1])) / self.sc
            moving = np.clip(v_fwd / 0.3, 0.0, 1.0)            # turning only counts while actually rolling
            terms = {
                "r_forward": 2.0 * np.clip(v_fwd, -0.5, 1.0) * riding,
                # bell curve: big payoff for being precise; linear term: a "warmer/colder" signal from any distance
                "r_steer": 3.0 * np.exp(-((yaw_rate - self.cmd) / 0.4) ** 2) * riding * moving,
                # kept >= 0 on purpose: a penalty here made quitting (ending the episode early) the best move
                "r_steer_lin": 1.5 * max(0.0, 1.0 - abs(yaw_rate - self.cmd) / 2.0),
                "r_skid": -2.0 * skid,
                **common,
            }
            self._yaw_err = abs(yaw_rate - self.cmd)

        terminated = False
        if up < 0.5:                      # tilted past 60 degrees: bailed
            terminated = True
        elif ride_dist > 0.15:            # board got away from the hand
            terminated = True
        elif not np.all(np.isfinite(obs)):  # physics blew up
            terminated = True
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        terms["r_fail"] = -5.0 if terminated else 0.0

        reward = float(sum(terms.values()))
        truncated = self.steps >= self.max_steps
        info = dict(terms)
        info["board_vx"] = float(d.qvel[self.board_dadr])
        info["distance"] = float(bpos[0] - self.start_x)
        info["hand_dist"] = float(hand_dist)
        info["riding"] = float(riding)
        info["cmd"] = self.cmd
        self.path_len += float(np.linalg.norm(d.qvel[self.board_dadr:self.board_dadr + 2])) * self.frame_skip * m.opt.timestep
        info["path_len"] = self.path_len
        if self.task == "steer":
            info["yaw_err"] = self._yaw_err
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera=self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


if __name__ == "__main__":
    import argparse

    from gymnasium.utils.env_checker import check_env

    p = argparse.ArgumentParser()
    p.add_argument("--hand", default="simple", choices=["simple", "leap"])
    p.add_argument("--park", action="store_true")
    p.add_argument("--task", default="push", choices=["push", "steer"])
    args = p.parse_args()

    env = FingerSkateEnv(hand=args.hand, park=args.park, task=args.task)
    check_env(env, skip_render_check=True)
    print("obs dim:", env.observation_space.shape, "act dim:", env.action_space.shape)
    print("controlled:", env.ctrl_names)

    obs, _ = env.reset(seed=0)
    tips = env.data.site_xpos[env.tip_sids]
    print("fingertip heights after settling (mm):", np.round(tips[:, 2] * 1000, 1), " touching:", env._tip_touch())
    total, sums = 0.0, {}
    for t in range(500):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        total += r
        for k, v in info.items():
            if k.startswith("r_"):
                sums[k] = sums.get(k, 0.0) + v
        if term or trunc:
            print(f"episode ended at step {t + 1} ({'terminated' if term else 'truncated'})")
            break
    print(f"random policy return: {total:.2f}, distance: {info['distance']:.3f} m")
    for k, v in sums.items():
        print(f"  {k:10s} {v:8.2f}")
