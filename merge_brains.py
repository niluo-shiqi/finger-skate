"""
Merge specialists into one brain. The student does the skating; for whatever trick is currently being called,
that trick's specialist says what IT would do in the student's situation, and the student copies that (DAgger).

    python merge_brains.py --out merged --base runs_gpu/six1/four_tricks.pt --teach kickflip=runs_gpu/kick2/best.pt heelflip=...
"""
import argparse, time
from pathlib import Path
import torch
from train_tricks import load_agent
from tricks_env import NAMES, TricksEnv

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--base", required=True, help="teaches cruising and every trick without its own specialist")
p.add_argument("--teach", nargs="*", default=[])
p.add_argument("--tricks", default=None, help="what to practise (repeat a name to practise it more)")
p.add_argument("--iters", type=int, default=1200)
a = p.parse_args()
spec = dict(x.split("=") for x in a.teach)
pool = (a.tricks or ",".join(["ollie", "shuvit", "manual", "nosemanual"] + list(spec) * 2)).split(",")
env = TricksEnv(4096, tricks=pool, midair=0.0, gap=(0.3, 3.0), episode_s=10.0)
env.tail_first, env.hold_turn = 0.5, 0.6
student, _ = load_agent(a.base, env)
base, _ = load_agent(a.base, env)
teach = {NAMES.index(k): load_agent(v, env)[0] for k, v in spec.items()}
for nm in spec:            # inputs the base has never seen used: give them sane normalisation, taken from the specialist
    i, t = env.one_hot_at + NAMES.index(nm), teach[NAMES.index(nm)]
    student.on.mean[i], student.on.var[i] = 0.1, 0.09
    if nm == "grind":
        student.on.mean[-4:], student.on.var[-4:] = t.on.mean[-4:], t.on.var[-4:].clamp(min=0.05)
opt = torch.optim.Adam(student.pi.parameters(), lr=5e-4)
out = Path("runs_gpu") / a.out
out.mkdir(parents=True, exist_ok=True)
BUF, buf, t0, o = 24, [], time.time(), env.obs
for it in range(1, a.iters + 1):
    X, Y, W = [], [], []
    with torch.no_grad():
        beta = max(0.0, 1 - it / 150)                        # the teachers hold the board at first, then let go
        boss = (torch.rand(env.n, 1, device=env.device) < beta)
        for _ in range(24):
            y = base.act(o)
            for k, t in teach.items():
                y = torch.where((env.trick == k)[:, None], t.act(o), y)
            y = y.clamp(-1.2, 1.2)
            X.append(o), Y.append(y), W.append(1.0 + 2.0 * (env.trick > 2).float())
            act = torch.where(boss, y, student.act(o)) + 0.08 * torch.randn_like(y)
            o = env.step(act)[0]
    buf.append((torch.cat(X), torch.cat(Y), torch.cat(W)))
    buf = buf[-BUF:]
    lr = 5e-4 * (1 - it / a.iters) + 2e-5
    for g in opt.param_groups:
        g["lr"] = lr
    for _ in range(24):
        bx, by, bw = buf[torch.randint(len(buf), (1,)).item()]
        j = torch.randint(len(bx), (16384,), device=env.device)
        loss = (((student.act(bx[j]).clamp(-1.5, 1.5) - by[j]) ** 2).mean(-1) * bw[j]).mean()
        opt.zero_grad(), loss.backward(), opt.step()
    if it % 100 == 0:
        st = env.pop_stats()
        print(f"it {it} {(time.time() - t0) / 60:.0f}min copy error {loss.item():.4f} | " + "  ".join(f"{k} {v['success']:.0%}" for k, v in st.items()), flush=True)
        with torch.no_grad():
            student.log_std[:] = -2.2
        torch.save(dict(agent=student.state_dict(), args=dict(tricks=",".join(dict.fromkeys(pool)), touch="full", vision="perfect", scene="leap_trick_scene.xml"), it=it), out / "last.pt")
