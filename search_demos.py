"""
Find examples of a trick by brute force, so the learner has somewhere good to practise from.

    skate_gpu/Scripts/python search_demos.py ollie shuvit kickflip

Starts 4096 hands in the same pop stance, gives each a random open-loop motion, keeps the best few percent, repeats
(cross-entropy method). Same simulator, same rules, same reward as training. Saves every state along the best
attempts to demos/<trick>.pt. Open-loop motions are brittle (they work from this one start), that's why we still need RL.
"""
import sys
from pathlib import Path

import torch

from tricks_env import *

N, HOLD_STEPS, T_START = 4096, 3, 0.24


def start(env, every):
    env.reset_idx(every)
    q = env.qpos0.repeat(env.n, 1).clone()
    q[:, env.qa[0]] = -0.037
    q[:, env.qa[2]] = 0.004
    env.qpos[:], env.qvel[:], env.ctrl[:] = q, 0, env.ctrl0
    env.target[:] = q[:, env.qa]
    env.psi[:], env.flipped[:], env.v_cmd[:], env.w_cmd[:] = 0, 0, 0, 0


def search(env, name, gens=70, seed=0, save=True, catch_gens=0):
    torch.manual_seed(seed)
    n, dev = env.n, env.device
    every = torch.ones(n, dtype=torch.bool, device=dev)
    ki = NAMES.index(name)
    T = int((env.TOTAL[ki].item() - T_START) / env.dt) + 1
    K = T // HOLD_STEPS + 1
    mu, sd = torch.zeros(K, 12, device=dev), torch.full((K, 12), 0.8, device=dev)
    flick = int((T_POP + 0.5 * env.TF[ki].item() - T_START) / env.dt) // HOLD_STEPS      # first motion chunk after the top of the flight
    gens += catch_gens
    for g in range(gens + 1):
        catching = g >= gens - catch_gens
        if catch_gens and g == gens - catch_gens:       # stage 2: the flick is good, keep it. Search only for how to catch the board
            sd[:flick], sd[flick:] = 0.03, 0.7
            print(f"  {name}: flick found, now searching for the catch")
        start(env, every)
        env.start(every, name)
        env.t[:] = T_START
        wp.capture_launch(env._kin_graph)
        env._measure(first=every)
        A = (mu + sd * torch.randn(n, K, 12, device=dev)).clamp(-1, 1)
        A[0] = mu.clamp(-1, 1)
        score, alive, ok, hi = torch.zeros(n, device=dev), torch.ones(n, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        lv = torch.zeros(n, device=dev)                # pitch at the top of the flight: 0 = level
        rec = []
        for i in range(T):
            if g == gens:
                rec.append([x.clone() for x in (env.qpos, env.qvel, env.target, env.t, env.flipped, env.acc, env.maxz, env.relabel_pending, env._obs()[0], A[:, i // HOLD_STEPS])] + [alive.clone()])
            hi = torch.maximum(hi, env.maxz * alive)
            _, _, r, done, _, _ = env.step(A[:, i // HOLD_STEPS])
            score += r * alive
            if catching and i * env.dt + T_START > T_POP + 0.5 * env.TF[ki].item():
                # fingers heading for the bolts, above the deck (board frame, so it follows the board as it comes round)
                bolts = torch.tensor([[0.03, 0.0, 0.009], [-0.04, 0.0, 0.009]], device=dev)
                miss = (env.tip_b - bolts).norm(dim=-1) * (1 + (env.tip_b[..., 2] < 0))
                score += alive * (4 * torch.exp(-miss / 0.03).mean(-1) + 2 * torch.exp(-miss / 0.1).mean(-1) + 3 * env.on_top.mean(-1))
            lv = torch.where(env.maxz > hi, env.pitch, lv)
            ok += alive * (env.last_done > 0)
            alive *= (~done).float()
        if catching:
            score += 300 * (ok > 0)
        top = score.topk(160).indices
        mu = 0.1 * mu + 0.9 * A[top].mean(0)
        sd = (0.1 * sd + 0.9 * A[top].std(0)).clamp(min=0.06 if g > gens * 0.7 else 0.15)
        if catching:
            sd[:flick] = 0.03
        if save and g % 10 == 0:
            print(f"  {name} gen {g}: best {score.max():.0f} elite {score[top].mean():.0f} height {1000 * hi[top].mean():.0f}mm landed {ok.mean():.1%} of all, {ok[top].mean():.0%} of elite", flush=True)
    if not save:
        return 1000 * hi[top].mean().item(), lv[top].mean().item(), ok[top].mean().item(), score[top].mean().item()
    good = top[ok[top] > 0]
    tag = "landed"
    if len(good) < 8:
        good, tag = top[:40], "best tries, NOT landed"
    print(f"  {name}: saving {len(good)} attempts ({tag})")
    keys = ("qpos", "qvel", "target", "t", "flipped", "acc", "maxz", "pending", "obs", "act")
    live = torch.stack([r[-1][good] for r in rec]).flatten() > 0
    D = {k: torch.stack([r[j][good] for r in rec]).flatten(0, 1)[live].cpu() for j, k in enumerate(keys)}
    Path("demos").mkdir(exist_ok=True)
    torch.save(D, f"demos/{name}.pt")


if __name__ == "__main__":
    env = TricksEnv(N, tricks=["ollie"], auto_command=False)
    for nm in sys.argv[1:] or ["ollie"]:
        search(env, nm, catch_gens=60 if "flip" in nm else 0)
