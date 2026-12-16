"""
Film a trained trick policy.

    skate_gpu/Scripts/python film.py --run ollie1 --line "cruise:1 ollie cruise:1 ollie" --out videos/ollie.mp4
    skate_gpu/Scripts/python film.py --run all --line "cruise:1 kickflip" --slow 4 --out videos/flip_slowmo.mp4

--line is a list of moves; cruise:SECONDS[:SPEED[:TURN]] rolls, anything else is a trick name.
It plays the line in many parallel worlds. By default it films world 0, which is an honest random pick.
--pick best films the world that landed the most tricks (the label in the corner says which).
"""
import argparse
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from real_senses import load_any
from tricks_env import NAMES, TricksEnv, load_model

CAMS = {"side": (90, -12, 0.42), "three": (130, -18, 0.45), "front": (160, -15, 0.45), "low": (100, -4, 0.36), "back": (50, -18, 0.45), "park": (118, -17, 0.62)}


def parse_line(s):
    out = []
    for tok in s.split():
        p = tok.split(":")
        if p[0] == "cruise":
            out.append(("cruise", float(p[1]) if len(p) > 1 else 1.0, float(p[2]) if len(p) > 2 else 0.5, float(p[3]) if len(p) > 3 else 0.0))
        else:
            out.append((p[0], 0, None, None))
    return out


@torch.no_grad()
def rollout(env, agent, line, stochastic=False):
    n, dev = env.n, env.device
    env.auto_command = False
    env.max_steps = 10 ** 9
    env.reset_idx(torch.ones(n, dtype=torch.bool, device=dev))
    env.qvel[:] = 0
    all_ = torch.ones(n, dtype=torch.bool, device=dev)
    env.command(all_, 0)
    env._measure(first=all_)
    obs, _ = env._obs()
    snap = lambda: torch.cat([env.qpos, env.mocap_pos[:, 0], env.mocap_quat[:, 0]], -1)      # board + hand + where the rail is
    qs, labels, results = [snap()], [""], []
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    for name, secs, speed, turn in line:
        if name == "cruise":
            env.v_cmd[:], env.w_cmd[:] = speed, turn
            steps = int(secs / env.dt)
        else:
            env.w_cmd[:] = 0
            env.start(all_, name)
            steps = int(round(env.TOTAL[NAMES.index(name)].item() / env.dt)) + 1
        env._measure()
        obs, _ = env._obs()
        got = torch.zeros(n, device=dev)
        for _ in range(steps):
            a = agent.dist(obs).sample() if stochastic else agent.act(obs)
            obs, _, _, done, _, _ = env.step(a)
            got = torch.where(env.last_done != 0, env.last_done, got)
            alive &= ~done
            qs.append(snap())
            labels.append(name)
        if name != "cruise":
            results.append((name, (got > 0) & alive))
    return torch.stack(qs).cpu().numpy(), labels, results, alive


def render(model, qs, labels, out, cam="three", fps=50, slow=1.0, size=(960, 540), caption=None, start=0, stop=None, hud=True):
    """qs: [T, nq] at 100 Hz"""
    d = mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = size
    r = mujoco.Renderer(model, size[1], size[0])
    az, el, dist = CAMS[cam]
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    bq = model.jnt_qposadr[model.joint("board_free").id]
    stride = 100.0 / fps / slow
    look, head = None, None
    font = ImageFont.load_default(size=26)
    small = ImageFont.load_default(size=18)
    w = imageio.get_writer(out, fps=fps, quality=8, macro_block_size=4) if out else None
    frames = []
    t = float(start)
    stop = stop or len(qs) - 1
    while t < stop:
        i = int(t)
        f = t - i
        q = qs[i] * (1 - f) + qs[min(i + 1, len(qs) - 1)] * f if slow > 1 else qs[i]
        d.qpos[:] = q[:model.nq]
        if model.nmocap and len(q) > model.nq:
            d.mocap_pos[0], d.mocap_quat[0] = qs[i][model.nq:model.nq + 3], qs[i][model.nq + 3:model.nq + 7]
        mujoco.mj_normalizeQuat(model, d.qpos)
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        p = q[bq:bq + 3].copy()
        p[2] = 0.03 + 0.35 * max(0, p[2] - 0.013)
        yaw = q[model.jnt_qposadr[model.joint("wrist_yaw").id]]
        k = 0.15 if look is not None else 1.0
        look = p if look is None else look + k * (p - look)
        look[:2] = p[:2]
        head = yaw if head is None else head + 0.03 * (yaw - head)
        c.lookat[:] = look
        c.azimuth, c.elevation, c.distance = np.degrees(head) + az, el, dist
        model.light_pos[0, :2] = model.light_pos0[0, :2] = p[0], p[1] - 0.6     # the sun follows the board, or its shadow runs out
        mujoco.mj_camlight(model, d)
        r.update_scene(d, c)
        im = r.render()
        if hud:
            im = Image.fromarray(im)
            dr = ImageDraw.Draw(im)
            lab = labels[min(i, len(labels) - 1)]
            if lab and lab != "cruise":
                dr.text((24, 20), lab, font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            if caption:
                dr.text((24, size[1] - 36), caption, font=small, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
            im = np.asarray(im)
        w.append_data(im) if w else frames.append(im)
        t += stride
    r.close()
    if w:
        w.close()
    return frames


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--ckpt", default="last.pt")
    p.add_argument("--line", default="cruise:1 ollie cruise:1")
    p.add_argument("--out", default="videos/clip.mp4")
    p.add_argument("--slow", type=float, default=1.0)
    p.add_argument("--cam", default="three", choices=list(CAMS))
    p.add_argument("--worlds", type=int, default=256)
    p.add_argument("--pick", default="first", choices=["first", "best"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--sheet", default=None, help="also save a contact sheet png of the first trick")
    a = p.parse_args()
    Path("videos").mkdir(exist_ok=True)
    ck = torch.load(Path("runs_gpu") / a.run / a.ckpt, map_location="cuda", weights_only=True).get("args") or dict(tricks="ollie", touch="full", vision="perfect", scene="leap_trick_scene.xml")      # (bad-eyes brains bring their own senses)
    env = TricksEnv(a.worlds, tricks=ck["tricks"].split(","), touch=ck["touch"], vision=ck["vision"], scene=ck["scene"], seed=a.seed)
    agent = load_any(Path("runs_gpu") / a.run / a.ckpt, env)
    qs, labels, res, alive = rollout(env, agent, parse_line(a.line))
    for nm, ok in res:
        print(f"  {nm:12s} landed in {ok.float().mean().item():.0%} of {a.worlds} worlds")
    score = sum(ok.float() for _, ok in res) if res else alive.float()
    w = int(score.argmax()) if a.pick == "best" else 0
    print(f"never bailed: {alive.float().mean().item():.0%}; filming world {w}, which landed {int(score[w])}/{len(res)}")
    m = load_model(ck["scene"])
    cap = f"{a.run}, {'1x' if a.slow == 1 else f'{a.slow:g}x slow motion'}"
    render(m, qs[:, w], labels, a.out, cam=a.cam, slow=a.slow, caption=cap)
    print("wrote", a.out)
    if a.sheet:
        i0 = next(i for i, l in enumerate(labels) if l not in ("", "cruise"))
        fr = render(m, qs[:, w], labels, None, cam=a.cam, fps=100, start=i0 + 24, stop=i0 + 24 + 48, size=(480, 300), hud=False)[::3]
        sheet = Image.new("RGB", (480 * 4, 300 * 4))
        for k, f in enumerate(fr[:16]):
            sheet.paste(Image.fromarray(f), (480 * (k % 4), 300 * (k // 4)))
        sheet.save(a.sheet)
