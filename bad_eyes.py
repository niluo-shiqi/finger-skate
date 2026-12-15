"""
Teach the main brain to skate with bad eyes and fingertip touch (see real_senses.py).
The student skates with its own senses; the coach sees the same moment perfectly and says what it would do.

    python bad_eyes.py --out felt1 --touch pad --memory 16 --iters 1500
    python bad_eyes.py --exam runs_gpu/merged2/last.pt --blind     (the old brain, given bad eyes)
"""
import argparse, json, time
from pathlib import Path
import torch
from real_senses import OWN, F, FeltAgent, Senses, Student, load_any
from train_tricks import load_agent
from tricks_env import NAMES, TricksEnv

ALL = ["ollie", "shuvit", "kickflip", "heelflip", "manual", "nosemanual", "grind"]


class Blinded:
    """the old brain with bad eyes: full old touch is dropped in favour of nothing it could misuse"""
    def __init__(self, env, ag):
        self.s, self.ag = Senses(env, "none"), ag

    def act(self, o):
        x, _ = self.s.look(o)
        feel = o[:, 86:102]                       # generous: keeps its old (leaky) touch
        return self.s.turn(self.ag.act(torch.cat([x[:, :86], feel, x[:, 86:90]], -1)).clamp(-1, 1))


@torch.no_grad()
def exam(env, ag, seed=100):
    """1 s of rolling, then the trick, 1024 fresh worlds each. Same worlds for every brain."""
    rng, out, every = torch.cuda.get_rng_state(), {}, torch.ones(env.n, dtype=torch.bool, device=env.device)
    for nm in ALL:
        torch.manual_seed(seed)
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


def show(r):
    return " ".join(f"{k} {v:.0%}" for k, v in r.items()) + f" | mean {sum(r.values()) / len(r):.1%}"


def train(a):
    env = TricksEnv(4096, tricks=ALL + ["kickflip", "heelflip", "grind"], midair=0.0, gap=(0.3, 3.0), episode_s=10.0, seed=a.seed)
    env.tail_first, env.hold_turn = 0.5, 0.6
    test = TricksEnv(1024, tricks=["ollie"], seed=100, auto_command=False)
    coach, _ = load_agent(a.coach, env)
    torch.manual_seed(a.seed)
    net = Student(a.memory).to(env.device)
    net.copy_coach(coach)
    if a.resume:
        net.load_state_dict(torch.load(a.resume, map_location=env.device, weights_only=True)["student"])
    me = FeltAgent(env, net, a.touch)
    out = Path("runs_gpu") / a.out
    out.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    H, T, N, K, dev = 24, 24 * 24, env.n, a.memory, env.device            # ring buffer: the last T control steps
    X, Y, G = torch.zeros(T, N, F, device=dev), torch.zeros(T, N, 12, device=dev), torch.zeros(T, N, 44, device=dev)
    W, AGE = torch.zeros(T, N, device=dev), torch.zeros(T, N, dtype=torch.long, device=dev)
    age, head, full, o, t0, best = torch.zeros(N, dtype=torch.long, device=dev), 0, 0, env.obs, time.time(), -1
    back = torch.arange(K, device=dev)
    log = open(out / "log.jsonl", "a")
    for it in range(1, a.iters + 1):
        with torch.no_grad():
            boss = torch.rand(N, 1, device=dev) < (0 if a.resume else max(0.0, 1 - it / 150))
            for _ in range(H):
                x, fresh = me.remember(o)
                age = torch.where(fresh, 0, age + 1)
                y = coach.act(o).clamp(-1.2, 1.2)
                X[head], Y[head], G[head], AGE[head] = x, me.senses.turn(y, -1), net.truth(o), age
                W[head] = 1.0 + 2.0 * (env.trick > 2).float()
                head, full = (head + 1) % T, min(full + 1, T)
                u = me.senses.turn(net(me.mem)[0])
                o = env.step(torch.where(boss, y, u) + a.shake * torch.randn_like(y))[0]
            if it <= 40 and not a.resume:
                z = X[:full].flatten(0, 1)
                net.mean[:], net.std[:] = z.mean(0), z.std(0).clamp(min=0.05)
        for g in opt.param_groups:
            g["lr"] = a.lr * (1 - it / a.iters) + 2e-5
        if full <= K:
            continue
        for _ in range(a.updates):
            ago = torch.randint(0, full - K, (16384,), device=dev)                      # 0 = newest; leave room for its memory
            n, t = torch.randint(N, (16384,), device=dev), (head - 1 - ago) % T
            h = (t[:, None] - torch.minimum(back[None], AGE[t, n][:, None])) % T         # never remember past a reset
            act, g = net(X[h, n[:, None]])
            miss = ((act.clamp(-1.5, 1.5) - Y[t, n]) ** 2).mean(-1)
            guess = ((g - G[t, n]) ** 2).clamp(max=9).mean(-1)
            loss = ((miss + a.guess * guess) * W[t, n]).mean()
            opt.zero_grad(), loss.backward()
            nn_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if it % 50 == 0:
            st = env.pop_stats()
            print(f"it {it} {(time.time() - t0) / 60:.1f}min copy error {miss.mean().item():.4f} guess error {guess.mean().item():.3f} | "
                  + " ".join(f"{k} {v['success']:.0%}" for k, v in st.items()), flush=True)
        if it % 250 == 0 or it == a.iters:
            r = exam(test, FeltAgent(test, net, a.touch))
            m = sum(r.values()) / len(r)
            log.write(json.dumps(dict(it=it, min=(time.time() - t0) / 60, touch=a.touch, memory=K, seed=a.seed, exam=r)) + "\n"), log.flush()
            print(f"   EXAM it {it}: {show(r)}", flush=True)
            ck = dict(student=net.state_dict(), K=K, touch=a.touch, it=it)
            torch.save(ck, out / "last.pt")
            if m > best:
                best = m
                torch.save(ck, out / "best.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--coach", default="runs_gpu/merged2/last.pt")
    p.add_argument("--touch", default="pad", choices=["none", "yesno", "pad"])
    p.add_argument("--memory", type=int, default=16)
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--updates", type=int, default=24)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--guess", type=float, default=0.05)
    p.add_argument("--shake", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume")
    p.add_argument("--exam")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--exam-seed", type=int, default=100)
    a = p.parse_args()
    if a.exam:
        env = TricksEnv(1024, tricks=["ollie"], seed=a.exam_seed, auto_command=False)
        ag = load_any(a.exam, env)
        print(a.exam, "BAD EYES" if a.blind else "", show(exam(env, Blinded(env, ag) if a.blind else ag, a.exam_seed)))
    else:
        train(a)
