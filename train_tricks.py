"""
PPO on the GPU for TricksEnv. Sim, rollout buffer and learning all stay on the 4090.

    skate_gpu/Scripts/python train_tricks.py --name ollie --tricks ollie --iters 1500
    skate_gpu/Scripts/python train_tricks.py --name all --tricks ollie,shuvit,kickflip,manual --resume runs_gpu/ollie/last.pt
    tensorboard --logdir runs_gpu
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from tricks_env import NAMES, T_POP, TricksEnv


LOG_STD_MIN = -2.5


class Norm(nn.Module):
    """running mean/std"""
    def __init__(self, n):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        m, v, k = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d, tot = m - self.mean, self.count + k
        self.var = (self.var * self.count + v * k + d ** 2 * self.count * k / tot) / tot
        self.mean = self.mean + d * k / tot
        self.count = torch.clamp(tot, max=2e8)

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-4)).clamp(-8, 8)


def mlp(i, o, hid=(512, 256, 128)):
    L = []
    for h in hid:
        L += [nn.Linear(i, h), nn.ELU()]
        i = h
    return nn.Sequential(*L, nn.Linear(i, o))


class Agent(nn.Module):
    def __init__(self, nobs, ncrit, na=12):
        super().__init__()
        self.on, self.cn = Norm(nobs), Norm(ncrit)
        self.pi, self.vf = mlp(nobs, na), mlp(ncrit, 1)
        self.log_std = nn.Parameter(torch.full((na,), -0.5))
        with torch.no_grad():
            self.pi[-1].weight *= 0.01

    def dist(self, o):
        return torch.distributions.Normal(self.pi(self.on(o)), self.log_std.clamp(LOG_STD_MIN, 0.3).exp(), validate_args=False)

    def value(self, c):
        return self.vf(self.cn(c)).squeeze(-1)

    def act(self, o):
        return self.pi(self.on(o))


def load_agent(path, env):
    ck = torch.load(path, map_location=env.device, weights_only=True)
    ag = Agent(env.nobs, env.ncrit).to(env.device)
    sd, me = ck["agent"], ag.state_dict()
    # brains from before the rail have fewer inputs. Slot in silent (zero-weight) ones so they behave exactly as before
    def widen(x, at, n, fill):
        new = torch.full((*x.shape[:-1], n), fill, device=x.device)
        return torch.cat([x[..., :at], new, x[..., at:]], -1)
    for x in env.obs_inserts(sd["pi.0.weight"].shape[1]):
        at, n = x
        for k, f in (("pi.0.weight", 0.0), ("on.mean", 0.0), ("on.var", 1.0), ("vf.0.weight", 0.0), ("cn.mean", 0.0), ("cn.var", 1.0)):
            sd[k] = widen(sd[k], at, n, f)
    assert sd["pi.0.weight"].shape == me["pi.0.weight"].shape, "checkpoint doesn't fit this env"
    ag.load_state_dict(sd)
    return ag, ck


def as_felt(D, env):
    """Demos were recorded with perfect eyes and full touch. Show them the way THIS hand would have sensed them."""
    x = D["obs"].clone()
    for at, n in env.obs_inserts(x.shape[1]):                       # recorded before the rail existed
        x = torch.cat([x[:, :at], torch.zeros(len(x), n, device=x.device), x[:, at:]], -1)
    if env.vision == "poor":                                        # board pose 4 steps (40 ms) late + noise, like the env does
        k = int((D["t"] == D["t"][0]).sum())                        # demos are stored time-major, k attempts side by side
        assert len(x) % k == 0
        b = x[:, -44:-20].reshape(-1, k, 24)
        late = torch.cat([b[:1].expand(4, -1, -1), b[:-4]]).reshape(-1, 24)
        x[:, -44:-20] = late + 0.05 * torch.randn_like(late)
    if env.touch == "none":
        x[:, -20:-4] = 0
    elif env.touch == "binary":
        x[:, -20:-18] = 0
        x[:, -16:-4] = 0
    return x


def demo_pairs(demos, env):
    """Copy only the flick (up to just after the pop). The searched catches mostly miss, so the learner has to work those out itself."""
    X, Y = [], []
    for D in demos:
        m = D["t"] < T_POP + 0.05
        X.append(as_felt(D, env)[m])
        Y.append(D["act"][m])
    return torch.cat(X), torch.cat(Y)


def pretrain(ag, env, a, steps=4000):
    """Copy the searched tricks before any RL, while still copying the old brain on everything else (so it can still skate)."""
    only = [NAMES.index(x) for x in (a.imitate_tricks or a.tricks).split(",")]
    demos = [D for i, D in env.demos.items() if i in only]
    old = {k: v.clone() for k, v in ag.state_dict().items()}
    teacher = Agent(env.nobs, env.ncrit).to(env.device)
    teacher.load_state_dict(old)
    X, Y = demo_pairs(demos, env)
    C = []
    with torch.no_grad():                       # what the old brain sees and does while cruising
        o = env.obs
        for _ in range(250):
            act = teacher.act(o)
            keep = ~torch.isin(env.trick, torch.tensor(only, device=env.device))      # everything we're not re-teaching
            C.append(o[keep][:512].clone())
            o = env.step(act + 0.1 * torch.randn_like(act))[0]
        C = torch.cat(C)
        for _ in range(20):
            ag.on.update(X)
        CY = teacher.act(C).clamp(-1, 1)
    opt = torch.optim.Adam(ag.pi.parameters(), lr=1e-3)
    for s in range(steps):
        j, c = torch.randint(len(X), (4096,), device=env.device), torch.randint(len(C), (4096,), device=env.device)
        l1 = ((ag.act(X[j] + 0.01 * torch.randn_like(X[j])) - Y[j]) ** 2).mean()
        l2 = ((ag.act(C[c]) - CY[c]) ** 2).mean()
        opt.zero_grad()
        (l1 + l2).backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (1 - s / steps) + 1e-5
    with torch.no_grad():
        ag.log_std[:] = a.start_log_std
    print(f"imitation: trick error {l1.item():.4f}, cruising error {l2.item():.4f} (from {len(X)} trick states, {len(C)} cruising states)", flush=True)
    env.pop_stats()


def train(a):
    global LOG_STD_MIN
    LOG_STD_MIN = a.std_floor
    out = Path("runs_gpu") / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    env = TricksEnv(a.n_envs, tricks=a.tricks.split(","), touch=a.touch, vision=a.vision, seed=a.seed, scene=a.scene,
                    midair=a.midair, ready=a.ready, gap=(a.gap * 0.5, a.gap * 1.5), episode_s=a.episode)
    env.tail_first, env.hold_turn = a.tail_first, a.hold_turn
    torch.manual_seed(a.seed)
    ag = Agent(env.nobs, env.ncrit).to(env.device)
    if a.resume:
        ag, _ = load_agent(a.resume, env)
        if a.copy_skill:                       # e.g. "ollie>grind": start the new trick as a copy of one it already knows
            src, dst = [env.one_hot_at + NAMES.index(x) for x in a.copy_skill.split(">")]
            with torch.no_grad():
                for net, nrm in ((ag.pi, ag.on), (ag.vf, ag.cn)):
                    net[0].weight[:, dst] = net[0].weight[:, src]
                    nrm.mean[dst], nrm.var[dst] = nrm.mean[src], nrm.var[src]
        with torch.no_grad():
            ag.log_std.clamp_(min=a.min_log_std)
    if a.imitate > 0 and env.demos:
        pretrain(ag, env, a)
    opt = torch.optim.Adam(ag.parameters(), lr=3e-4, eps=1e-5)
    lr = 3e-4
    tb = SummaryWriter(str(out))
    # searched attempts: imitate them at first (fades out), so the learner doesn't have to stumble on the pop by luck
    demo = None
    if a.imitate > 0 and env.demos:
        sel = [D for i, D in env.demos.items() if NAMES[i] in (a.imitate_tricks or a.tricks).split(",")]
        demo = demo_pairs(sel, env)
        print(f"imitating {len(demo[0])} demo states at first")
    log = open(out / "log.jsonl", "a")
    T, N = a.horizon, a.n_envs
    gam, lam = 0.99, 0.95
    o, c = env.obs, env.crit
    B = {k: torch.zeros(T, N, *s, device=env.device) for k, s in
         dict(o=(env.nobs,), c=(env.ncrit,), a=(12,), lp=(), v=(), r=(), d=()).items()}
    mu_b, sd_b = torch.zeros(T, N, 12, device=env.device), None
    t0 = time.time()
    best = -1
    for it in range(1, a.iters + 1):
        rsum, tms = 0.0, {}
        with torch.no_grad():
            for t in range(T):
                ag.on.update(o), ag.cn.update(c)
                D = ag.dist(o)
                act = D.sample()
                B["o"][t], B["c"][t], B["a"][t], B["lp"][t], B["v"][t] = o, c, act, D.log_prob(act).sum(-1), ag.value(c)
                mu_b[t], sd_b = D.mean, D.stddev[0].clone()
                o, c, r, done, timeout, terms = env.step(act)
                rsum += r.mean().item()
                r = r * 0.1
                if env.final_crit is not None:             # time limit isn't a failure: bootstrap
                    r = r + gam * ag.value(env.final_crit) * timeout
                # a bail normally costs the whole future, which makes flips terrifying. For flips it only costs 40% of it
                r = r + gam * 0.6 * B["v"][t].mean() * env.soft_fail
                B["r"][t], B["d"][t] = r, done.float()
                for k, v in terms.items():
                    tms[k] = tms.get(k, 0.0) + torch.nan_to_num(v).item() / T
            nv = ag.value(c)
            adv, g = torch.zeros_like(B["r"]), 0.0
            for t in reversed(range(T)):
                nd = 1 - B["d"][t]
                delta = B["r"][t] + gam * nv * nd - B["v"][t]
                g = delta + gam * lam * nd * g
                adv[t], nv = g, B["v"][t]
            ret = adv + B["v"]
        F = {k: v.flatten(0, 1) for k, v in B.items()}
        advf, retf, muf = adv.flatten(), ret.flatten(), mu_b.flatten(0, 1)
        advf = (advf - advf.mean()) / (advf.std() + 1e-8)
        kls = []
        for ep in range(a.epochs):
            for idx in torch.randperm(T * N, device=env.device).chunk(a.minibatches):
                D = ag.dist(F["o"][idx])
                lp = D.log_prob(F["a"][idx]).sum(-1)
                ratio = (lp - F["lp"][idx]).exp()
                A = advf[idx]
                pl = -torch.min(ratio * A, ratio.clamp(0.8, 1.2) * A).mean()
                v = ag.value(F["c"][idx])
                vc = F["v"][idx] + (v - F["v"][idx]).clamp(-0.2, 0.2)
                vl = torch.max((v - retf[idx]) ** 2, (vc - retf[idx]) ** 2).mean()
                ent = D.entropy().sum(-1).mean()
                loss = pl + vl - a.ent * ent
                if it <= a.critic_first:          # new tricks, new returns: let the critic catch up before touching the policy
                    loss = vl
                if demo is not None and it <= a.imitate:
                    j = torch.randint(len(demo[0]), (8192,), device=env.device)
                    miss = (ag.act(demo[0][j]) - demo[1][j])
                    loss = loss + 5.0 * (1 - it / a.imitate) * (miss ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ag.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    sd = D.stddev[0]
                    kl = (torch.log(sd / sd_b) + (sd_b ** 2 + (D.mean - muf[idx]) ** 2) / (2 * sd ** 2) - 0.5).sum(-1).mean().item()
                kls.append(kl)
                if it <= a.critic_first:
                    continue
                lr = max(1e-5, lr / 1.3) if kl > 0.02 else (min(1e-3, lr * 1.3) if kl < 0.005 else lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr
        steps = it * T * N
        if it % 25 == 0 or it == a.iters:
            st = env.pop_stats()
            rec = dict(it=it, steps=steps, rew=rsum / T, std=ag.log_std.exp().mean().item(), lr=lr, min=(time.time() - t0) / 60,
                       **tms, **{f"{k}/{kk}": vv for k, s in st.items() for kk, vv in s.items()})
            log.write(json.dumps(rec) + "\n")
            log.flush()
            for k, v in rec.items():
                tb.add_scalar(k, v, steps)
            if it % 100 == 0 or it == a.iters:
                s = "  ".join(f"{k} {v['success']:.0%} {v['height_mm']:.0f}mm rot{v['rot']:.1f}" for k, v in st.items())
                print(f"it {it} {steps / 1e6:.0f}M {rec['min']:.1f}min rew {rec['rew']:.2f} std {rec['std']:.2f} "
                      f"v_err {tms['roll_err']:.2f} w_err {tms['turn_err']:.2f} ride {tms['riding']:.2f} | {s}", flush=True)
            torch.save(dict(agent=ag.state_dict(), args=vars(a), it=it), out / "last.pt")
            real = [v["success"] for k, v in st.items() if k != "from_stance"]
            mean_ok = sum(real) / max(1, len(real))
            if st and mean_ok > best:
                best = mean_ok
                torch.save(dict(agent=ag.state_dict(), args=vars(a), it=it), out / "best.pt")
    print("done, best mean success", round(best, 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--tricks", default="ollie")
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--n-envs", type=int, default=4096)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--ent", type=float, default=0.003)
    p.add_argument("--touch", default="full", choices=["none", "binary", "full"])
    p.add_argument("--vision", default="perfect", choices=["perfect", "poor"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scene", default="leap_trick_scene.xml")
    p.add_argument("--resume", default=None)
    p.add_argument("--min-log-std", type=float, default=-1.2)
    p.add_argument("--imitate", type=int, default=0, help="imitate demos/*.pt for this many iterations, fading out")
    p.add_argument("--imitate-tricks", default=None, help="only imitate these (default: all with demos)")
    p.add_argument("--start-log-std", type=float, default=-1.9, help="steady hands: more shaking than exp(-1.6) makes pops fail")
    p.add_argument("--copy-skill", default=None, help="'ollie>grind': start grind as a copy of ollie")
    p.add_argument("--critic-first", type=int, default=0)
    p.add_argument("--std-floor", type=float, default=-2.5, help="exploration noise never drops below exp(this)")
    p.add_argument("--midair", type=float, default=0.3, help="share of episodes that start inside a trick")
    p.add_argument("--ready", type=float, default=0.4, help="share of those that start on the ground in the pop stance")
    p.add_argument("--gap", type=float, default=1.2, help="mean seconds of cruising between tricks")
    p.add_argument("--hold-turn", type=float, default=0.0, help="practise steering during manuals, up to this many rad/s")
    p.add_argument("--tail-first", type=float, default=0.0, help="share of episodes that start rolling tail-first")
    p.add_argument("--episode", type=float, default=8.0)
    train(p.parse_args())

