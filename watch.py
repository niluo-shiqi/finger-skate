"""
Watch a policy (or random actions) skate.

    python watch.py --random                       # just look at the env, no model
    python watch.py --random --park                # the skatepark
    python watch.py --random --hand leap           # the LEAP hand
    python watch.py --run runs/leap_push --latest --park   # trained LEAP policy, in the park
    python watch.py --run runs/leap_steer --latest         # steering (task is read from the run)
    python watch.py --run runs/push                # live viewer with the trained policy
    python watch.py --run runs/push --video push.mp4 --seconds 10

macOS: the live viewer needs `mjpython watch.py ...` instead of `python`.
Headless Linux: video mode needs `MUJOCO_GL=egl python watch.py ...`.
"""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from finger_skate_env import FingerSkateEnv


def episode_line(ret, info):
    if "yaw_err" in info:   # steer task
        cmd = info["cmd"]
        turn = "straight" if cmd == 0 else f"turn {'left' if cmd > 0 else 'right'} {abs(cmd):.2f} rad/s"
        return f"episode return {ret:.1f}, command {turn}, rode {info['path_len']:.2f} m"
    return f"episode return {ret:.1f}, distance {info['distance']:.2f} m"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/push", help="folder with final_model.zip and vecnormalize.pkl")
    p.add_argument("--checkpoint", default=None, help="optional: a specific checkpoint .zip instead of final_model")
    p.add_argument("--latest", action="store_true", help="use the newest checkpoint (works while training is running)")
    p.add_argument("--random", action="store_true")
    p.add_argument("--video", default=None, help="save an mp4 instead of opening a viewer")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--hand", default=None, choices=["simple", "leap"], help="default: whatever the run used")
    p.add_argument("--park", action="store_true", help="skatepark instead of flat ground")
    p.add_argument("--task", default=None, choices=["push", "steer"], help="default: whatever the run used")
    args = p.parse_args()

    hand = args.hand
    if hand is None:
        hand_file = Path(args.run) / "hand.txt"
        hand = hand_file.read_text().strip() if (hand_file.exists() and not args.random) else "simple"
    task = args.task
    if task is None:
        task_file = Path(args.run) / "task.txt"
        task = task_file.read_text().strip() if (task_file.exists() and not args.random) else "push"
    venv = DummyVecEnv([lambda: FingerSkateEnv(hand=hand, park=args.park, task=task)])
    model = None
    if not args.random:
        run = Path(args.run)
        model_path = Path(args.checkpoint) if args.checkpoint else None
        if args.latest:
            ckpts = list((run / "checkpoints").glob("ppo_*_steps.zip"))
            # skip a checkpoint that's still being written (its vecnormalize file lands a moment later)
            ckpts = [c for c in ckpts
                     if (c.parent / f"ppo_vecnormalize_{c.stem.split('_')[-2]}_steps.pkl").exists()]
            if not ckpts:
                raise SystemExit("no checkpoints yet, the first one appears after ~200k steps")
            model_path = max(ckpts, key=lambda f: int(f.stem.split("_")[-2]))

        if model_path is not None:
            # checkpoint ppo_400000_steps.zip pairs with ppo_vecnormalize_400000_steps.pkl
            n = model_path.stem.split("_")[-2]
            vecnorm_path = model_path.parent / f"ppo_vecnormalize_{n}_steps.pkl"
            print(f"loading checkpoint at {int(n):,} steps")
        else:
            model_path = run / "final_model.zip"
            vecnorm_path = run / "vecnormalize.pkl"

        venv = VecNormalize.load(str(vecnorm_path), venv)
        venv.training = False      # freeze the running mean/std
        venv.norm_reward = False
        model = PPO.load(str(model_path), device="cpu")

    base = (venv.venv if isinstance(venv, VecNormalize) else venv).envs[0]
    obs = venv.reset()

    def act(obs):
        if model is None:
            return np.array([base.action_space.sample()])
        return model.predict(obs, deterministic=True)[0]

    n_steps = int(args.seconds * 50)
    ep_return = 0.0

    if args.video:
        import imageio
        renderer = mujoco.Renderer(base.model, 480, 640)
        frames = []
        for _ in range(n_steps):
            obs, r, done, info = venv.step(act(obs))
            ep_return += r[0]
            renderer.update_scene(base.data, camera=base.camera)
            frames.append(renderer.render())
            if done[0]:
                print(episode_line(ep_return, info[0]))
                ep_return = 0.0
        imageio.mimsave(args.video, frames, fps=50)
        print("wrote", args.video)
        return

    from mujoco import viewer as mj_viewer   # (a plain 'import mujoco.viewer' here would break --video)
    with mj_viewer.launch_passive(base.model, base.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = base.model.camera(base.camera).id
        while viewer.is_running():
            t0 = time.time()
            obs, r, done, info = venv.step(act(obs))
            ep_return += r[0]
            if done[0]:
                print(episode_line(ep_return, info[0]))
                ep_return = 0.0
            viewer.sync()
            time.sleep(max(0.0, 0.02 - (time.time() - t0)))   # real time


if __name__ == "__main__":
    main()
