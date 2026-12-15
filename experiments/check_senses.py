"""Sanity checks for real_senses.py: perfect senses must reproduce the coach, pads must be physically sensible."""
import sys
sys.path.insert(0, ".")
import torch
from real_senses import Senses, Student, orthogonals
from train_tricks import load_agent
from tricks_env import TricksEnv

env = TricksEnv(512, tricks=["ollie", "shuvit", "grind"], midair=0.0, gap=(0.3, 1.0))
coach, _ = load_agent("runs_gpu/merged2/last.pt", env)
s, b = Senses(env, "pad", "perfect"), Senses(env, "pad", "bad")
past = []
with torch.no_grad():
    for i in range(250):
        o = env.obs
        x, _ = s.look(o)
        y, _ = b.look(o)
        past.append(o.clone())
        o = env.step(coach.act(o))[0]
        if i == 200:
            print("perfect senses vs env, biggest difference (should be ~0):", (x[:, :86] - past[-1][:, :86]).abs().max().item(), (x[:, 86:90] - past[-1][:, -4:]).abs().max().item())
            ok = env.steps > 20
            d = y[ok][:, 62:86]
            for k in range(7):
                print(f"   bad eyes vs {k * 10} ms ago: rms {(d - past[-1 - k][ok][:, 62:86]).pow(2).mean().sqrt().item():.4f}")
    f = env.tip_found > 0
    S = torch.stack([env.sens[:, env.sadr[k]:env.sadr[k] + 10] for k in ("touch_index", "touch_middle")], 1)
    spot = (S[..., 4:7] - env.sxpos[:, env.tips]).norm(dim=-1)[f]
    print("contact spot to tip site [mm]: median", 1000 * spot.median().item(), "max", 1000 * spot.max().item())
    from tricks_env import qmat
    R = qmat(s.site_q[:, env.tips].reshape(-1, 4)).view(env.n, 2, 3, 3)
    bid = torch.tensor(env.m.site_bodyid[env.tips.cpu().numpy()], device='cuda').long()
    off = torch.tensor([0, -0.048, 0.015], device='cuda')
    print('site = body + R * offset, error [mm]:', 1000 * (env.xpos[:, bid] + R @ off - env.sxpos[:, env.tips]).abs().max().item())
    nrm = S[..., 7:10][f]
    p, q = orthogonals(nrm)
    print("frame orthonormal:", (p * nrm).sum(-1).abs().max().item(), (q.norm(dim=-1) - 1).abs().max().item())
    print("pad reading std:", [round(v, 2) for v in s.pads()[f.all(1)].std(0).tolist()])
    net = Student(16).cuda()
    net.copy_coach(coach)
    print("layers copied:", all(torch.equal(u.weight[:, :v.weight.shape[1]], v.weight) for u, v in zip(net.pi, coach.pi) if hasattr(u, "weight")))
