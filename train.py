"""
Train level 1 (push) with PPO.

    python train.py                      # 5M steps, 16 parallel envs
    python train.py --steps 2e6 --n-envs 24 --name push_v2
    python train.py --hand leap --name leap_push
    python train.py --hand leap --task steer --name leap_steer
    python train.py --hand leap --task steer --name leap_steer2 --resume runs/leap_steer/checkpoints/ppo_3200000_steps.zip
    tensorboard --logdir runs            # watch it learn
"""
import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from finger_skate_env import FingerSkateEnv


class RewardTermLogger(BaseCallback):
    """Logs each reward term separately, so you can see WHAT the policy is optimizing."""

    def _on_step(self):
        for info in self.locals["infos"]:
            for k, v in info.items():
                if k.startswith("r_") or k in ("board_vx", "riding", "yaw_err"):
                    self.logger.record_mean(f"terms/{k}", v)
            if "episode" in info:  # added by the Monitor wrapper at episode end
                self.logger.record_mean("terms/episode_distance_m", info["distance"])
                self.logger.record_mean("terms/episode_path_m", info["path_len"])
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=float, default=5e6)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--name", default="push")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hand", default="simple", choices=["simple", "leap"])
    p.add_argument("--task", default="push", choices=["push", "steer"])
    p.add_argument("--resume", default=None, help="keep training from a checkpoint .zip (same hand + task)")
    args = p.parse_args()

    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "hand.txt").write_text(args.hand)  # so watch.py knows which hand + task this run used
    (out / "task.txt").write_text(args.task)

    env = make_vec_env(FingerSkateEnv, n_envs=args.n_envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                       env_kwargs=dict(hand=args.hand, task=args.task))
    # Normalizing obs and rewards matters a lot: board positions are ~0.01 m,
    # joint speeds are ~10 rad/s. Without this the network sees wildly different scales.
    if args.resume:
        # pick up where an earlier run left off: same weights, same observation statistics
        ck = Path(args.resume)
        n = ck.stem.split("_")[-2]
        env = VecNormalize.load(str(ck.parent / f"ppo_vecnormalize_{n}_steps.pkl"), env)
        env.training, env.norm_reward = True, True
        model = PPO.load(str(ck), env=env, device="cpu", tensorboard_log="runs")
        print(f"resuming from {ck} ({int(n):,} steps)")
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

        model = PPO(
            "MlpPolicy",
            env,
            n_steps=1024,          # steps per env per rollout -> 16 envs x 1024 = 16k samples per update
            batch_size=4096,
            n_epochs=5,
            learning_rate=3e-4,
            gamma=0.99,            # cares about ~100 steps (2 s) into the future
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-0.5),
            tensorboard_log="runs",
            device="cpu",          # small MLP: CPU is as fast as GPU here, sim is the bottleneck
            seed=args.seed,
            verbose=1,
        )

    ckpt = CheckpointCallback(
        save_freq=max(200_000 // args.n_envs, 1),
        save_path=str(out / "checkpoints"),
        name_prefix="ppo",
        save_vecnormalize=True,
    )
    model.learn(total_timesteps=int(args.steps), callback=[ckpt, RewardTermLogger()], tb_log_name=args.name)

    model.save(out / "final_model")
    env.save(str(out / "vecnormalize.pkl"))   # needed at test time, the policy expects normalized obs
    print(f"saved to {out}")


if __name__ == "__main__":   # required for SubprocVecEnv on Windows/macOS
    main()
