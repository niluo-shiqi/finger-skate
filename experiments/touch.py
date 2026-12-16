"""
FLAWED, kept for the record: "full" touch leaks the board's true position. The honest rerun is bad_eyes.py (JOURNAL #19).

Does feeling the board help? Fresh brains, same coach, same practice time. Only the senses differ.

    touch:   none | binary (contact yes/no) | full (contact, 3D force, where on the pad)
    vision:  perfect | poor (board pose arrives 40 ms late with noise, more like a real camera)

The coach (runs_gpu/merged2) has perfect senses and says what it would do; the student does the skating with its own senses.
(Version 1 learned from scratch with RL. After 13 minutes the first brain still couldn't stand on the board, so it would only have compared zeros.)

    skate_gpu/Scripts/python experiments/touch.py
"""
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, ".")
from tricks_env import NAMES, TricksEnv
from train_tricks import Agent, load_agent

ITERS, SEEDS, EXAM_AT = 500, (0, 1, 2), (100, 250, 500)
COND = (("poor", "none"), ("poor", "binary"), ("poor", "full"), ("perfect", "none"), ("perfect", "full"))
TRICKS = ["ollie", "shuvit", "kickflip", "manual", "grind"]
COACH = "runs_gpu/merged2/last.pt"
OUT = Path("runs_gpu/touch_exam.json")
res = json.loads(OUT.read_text()) if OUT.exists() else {}


def coach_view(env):
    """what the coach sees: the same moment with perfect senses (the env keeps the truth in its privileged vector)"""
    x, p = env.obs.clone(), env.crit[:, env.nobs:]
    x[:, -44:-20], x[:, -20:-4] = p[:, :24], p[:, 24:40]
    return x


@torch.no_grad()
def exam(env, ag):
    """noise off, every student gets the same 1024 fresh worlds"""
    out, rng = {}, torch.cuda.get_rng_state()
    every = torch.ones(env.n, dtype=torch.bool, device=env.device)
    for nm in TRICKS:
        torch.manual_seed(100)
        env.reset_idx(every)
        env.command(every, 0)
        env.v_cmd[:], env.w_cmd[:] = torch.linspace(0.3, 0.7, env.n, device=env.device), 0.0
        env._measure(first=every)
        o, alive, ok = env._obs()[0], every.clone(), ~every
        for i in range(100 + int(env.TOTAL[NAMES.index(nm)].item() * 100) + 2):
            if i == 100:
                env.start(every, nm)
                env._measure()
                o = env._obs()[0]
            o, _, _, done, _, _ = env.step(ag.act(o))
            ok |= (env.last_done > 0) & alive
            alive &= ~done
        out[nm] = round(ok.float().mean().item(), 4)
    torch.cuda.set_rng_state(rng)
    return out


for s in SEEDS:
    for v, t in COND:
        key = f"{v}/{t}/{s}"
        if key in res:
            continue
        t0 = time.time()
        env = TricksEnv(4096, tricks=TRICKS, touch=t, vision=v, seed=s, midair=0.0, gap=(0.3, 1.0), episode_s=6.0)
        test = TricksEnv(1024, tricks=["ollie"], touch=t, vision=v, seed=100, auto_command=False)
        coach, _ = load_agent(COACH, env)
        torch.manual_seed(s)
        ag = Agent(env.nobs, env.ncrit).to(env.device)
        opt = torch.optim.Adam(ag.pi.parameters(), lr=1e-3)
        buf, res_k = [], {}
        for it in range(1, ITERS + 1):
            X, Y = [], []
            with torch.no_grad():
                boss = torch.rand(env.n, 1, device=env.device) < max(0.0, 1 - it / 100)
                for _ in range(24):
                    o, y = env.obs, coach.act(coach_view(env)).clamp(-1.2, 1.2)
                    ag.on.update(o)
                    X.append(o.clone()), Y.append(y)
                    env.step(torch.where(boss, y, ag.act(o)) + 0.08 * torch.randn_like(y))
            buf = (buf + [(torch.cat(X), torch.cat(Y))])[-24:]
            for g in opt.param_groups:
                g["lr"] = 1e-3 * (1 - it / ITERS) + 2e-5
            for _ in range(24):
                bx, by = buf[torch.randint(len(buf), (1,)).item()]
                j = torch.randint(len(bx), (16384,), device=env.device)
                loss = ((ag.act(bx[j]).clamp(-1.5, 1.5) - by[j]) ** 2).mean()
                opt.zero_grad(), loss.backward(), opt.step()
            if it in EXAM_AT:
                res_k[str(it)] = dict(exam(test, ag), copy_error=round(loss.item(), 5))
        res[key] = res_k
        OUT.write_text(json.dumps(res, indent=1))
        print(f"{key} {(time.time() - t0) / 60:.1f}min", "  |  ".join(f"it{k}: " + " ".join(f"{a} {b:.0%}" if a != "copy_error" else f"err {b:.4f}" for a, b in x.items()) for k, x in res_k.items()), flush=True)
        del env, test, coach, ag, opt, buf, X, Y
        torch.cuda.empty_cache()
print("ALL DONE")
