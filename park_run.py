"""
Skate the plaza. Obstacles are fixed; a simple "director" steers the board down the line and calls each trick
when the obstacle is the right distance away. The brain was never trained in the plaza.

    python park_run.py --brain runs_gpu/merged/last.pt --out videos/park.mp4
"""
import argparse, json
from pathlib import Path
import torch
from film import render
from train_tricks import load_agent
from tricks_env import NAMES, RAIL_GAP, RAIL_LEN, RAIL_SIDE, REST_Z, T_POP, TricksEnv, load_model

p = argparse.ArgumentParser()
p.add_argument("--brain", required=True)
p.add_argument("--out", default="videos/park.mp4")
p.add_argument("--worlds", type=int, default=512)
p.add_argument("--skip", default="", help="tricks to leave out")
p.add_argument("--pick", default="median", choices=["median", "best"], help="median = a run that landed the typical number of tricks")
p.add_argument("--no-video", action="store_true")
p.add_argument("--tune", action="store_true", help="every world tries its own takeoff point and speed; prints what works")
p.add_argument("--seed", type=int, default=3)
p.add_argument("--trace", action="store_true")
p.add_argument("--until", type=float, default=21.2)
a = p.parse_args()
line = [x for x in json.load(open("plaza.json")) if x[2] not in a.skip.split(",")]
env = TricksEnv(a.worlds, tricks=["ollie"], auto_command=False, scene="leap_plaza_scene.xml", seed=a.seed)
ag, _ = load_agent(a.brain, env)
n, dev = env.n, env.device
every = torch.ones(n, dtype=torch.bool, device=dev)
env.max_steps = 10 ** 9
env.fixed_rail = (next(x for w, x, _ in line if w == "rail"), 0.0) if any(w == "rail" for w, _, _ in line) else None
env.reset_idx(every)
env.qvel[:], env.v_cmd[:], env.w_cmd[:] = 0, 0.5, 0
q = env.qpos
half = env.psi / 2                                      # everyone starts at the origin facing down the line, give or take a little
q[:, env.bq + 3:env.bq + 7] = torch.tensor([1.0, 0, 0, 0], device=dev)
q[:, env.qa[3]] = 0.0
env.target[:] = q[:, env.qa]
env.psi[:] = 0
env.place_rail(every, 0.0)
env.command(every, 0)
env._measure(first=every)
o = env._obs()[0]
SPEED = {"ollie": 0.55, "kickflip": 0.58, "heelflip": 0.6, "shuvit": 0.48, "grind": 0.52, "manual": 0.6, "nosemanual": 0.48}      # from --tune
nxt = torch.zeros(n, dtype=torch.long, device=dev)
off = (torch.rand(n, len(line) + 1, device=dev) * 0.16 - 0.08) * a.tune           # takeoff this much later [m]
vmul = 1 + (torch.rand(n, len(line) + 1, device=dev) * 0.5 - 0.35) * a.tune
row = torch.arange(n, device=dev)
# a trick 'over' something only counts if the board was really over it, not beside it (half-lengths in m)
HALF = {"pencil": 0.085, "pencils": 0.085, "match": 0.12, "paint": 0.11}
halfw = torch.tensor([HALF.get(w, 1e9) for w, _, _ in line], device=dev)
y_at = torch.full((n, len(line)), float("nan"), device=dev)
x_old = env.bpos[:, 0].clone()
alive, snaps, names, calls, wlog = every.clone(), [], [], {}, []
landed = torch.zeros(n, len(line), device=dev)
cur = torch.full((n,), -1, dtype=torch.long, device=dev)
xs = torch.tensor([x for _, x, _ in line] + [1e9], device=dev)
tid = torch.tensor([NAMES.index(t) for _, _, t in line] + [0], device=dev)
sp = torch.tensor([SPEED[t] for _, _, t in line] + [0.4], device=dev)
# distance from 'go' to the top of the jump = a + b * speed, measured by experiments/where_is_the_jump.py, then nudged by --tune
JUMP = {"ollie": (0.027, 0.443), "kickflip": (0.061, 0.332), "shuvit": (0.057, 0.462)}
fit = torch.tensor([JUMP.get(t, (0.1, 0.4)) for _, _, t in line] + [(0.0, 0.0)], device=dev)
hold = env.HOLD[tid] > 0
rail = env.RAIL[tid] > 0
with torch.no_grad():
    for i in range(8000):
        x, y, v = env.bpos[:, 0], env.bpos[:, 1], env.v_h[:, 0]
        cruising = env.trick == 0
        # steer back to the middle of the line: aim at a point 0.5 m ahead
        yaw = env.psi
        lane = torch.where(rail[nxt] & (xs[nxt] - x < 1.6), -RAIL_SIDE, 0.0)          # roll up beside the rail, not into it
        want = torch.atan2(lane - y, torch.full_like(y, 0.35))
        err = torch.atan2(torch.sin(want - yaw), torch.cos(want - yaw))
        env.w_cmd = torch.where(cruising, (3.0 * err).clamp(-1.2, 1.2), torch.where(env.HOLD[env.trick] > 0, (2.0 * err).clamp(-0.6, 0.6), 0.0))
        env.v_cmd = torch.where(cruising, sp[nxt] * vmul[row, nxt], env.v_cmd)
        # be at the top of the jump when over the obstacle / just short of the rail at the pop / start of the painted zone
        lead = torch.where(hold[nxt], torch.full_like(v, 0.45), fit[nxt, 0] + fit[nxt, 1] * v)
        lead = torch.where(rail[nxt], T_POP * 0.5 * (v + 0.7) + RAIL_GAP - 0.045 + RAIL_LEN / 2, lead)
        lead = lead - off[row, nxt]
        go = cruising & (xs[nxt] - x <= lead) & alive & (nxt < len(line))
        if go.any():
            for k in nxt[go].unique().tolist():
                g = go & (nxt == k)
                calls.setdefault(k, []).append(torch.stack([y[g], env.psi[g], v[g], env.v_h[g, 1], env.w_yaw[g], env.flipped[g]], -1))
            env.command(go, tid[nxt])
            env.relabel_pending[go] = True
            cur = torch.where(go, nxt, cur)
            nxt = torch.where(go, nxt + 1, nxt)
        env._measure()
        o, _, _, done, _, _ = env.step(ag.act(env._obs()[0]))
        crossed = (x_old[:, None] < xs[None, :-1]) & (env.bpos[:, :1] >= xs[None, :-1])
        y_at = torch.where(crossed, env.bpos[:, 1:2], y_at)
        x_old = env.bpos[:, 0].clone()
        ok = (env.last_done > 0) & alive
        landed[ok.nonzero()[:, 0], cur[ok]] = 1
        alive &= ~done
        snaps.append(torch.cat([env.qpos, env.mocap_pos[:, 0], env.mocap_quat[:, 0]], -1).cpu())
        names.append(env.trick.cpu())
        wlog.append(torch.stack([env.w_cmd, env.psi], -1).cpu())
        if (~alive | (x > a.until)).all():
            break
beside = landed.bool() & ~(y_at.abs() < halfw) & (halfw < 1e8)
landed = landed * ~beside
tot = landed.sum(1)
print(f"{n} runs, {i / 100:.0f} s. finished without bailing: {alive.float().mean():.0%}. landed everything: {(tot == len(line)).float().mean():.0%}. typical run: {int(tot.median())}/{len(line)}")
for k, (w, x, t) in enumerate(line):
    reached = (nxt > k).float().mean().item()
    print(f"   {x:5.1f} m  {t:10s} {('over ' + w) if w in ('pencil', 'pencils', 'match') else w or '':14s} landed in {landed[:, k].mean():.0%} of runs (reached by {reached:.0%}, landed beside it {beside[:, k].float().mean():.0%})", end="")
    if k in calls:
        c = torch.cat(calls[k])
        md, sd = c.median(0).values, c.std(0)
        print(f"   [at the call: {1000 * md[0]:.0f}+-{1000 * sd[0]:.0f} mm off centre, heading {57 * md[1]:.1f}+-{57 * sd[1]:.1f} deg, {md[2]:.2f}+-{sd[2]:.2f} m/s, turning {md[4]:.2f}+-{sd[4]:.2f}, tail-first {c[:, 5].mean():.0%}]", end="")
    print()
if a.tune:
    for k, (w, x, t) in enumerate(line):
        g = nxt > k
        f = lambda val, lo, hi, m=5: "  ".join(f"{lo + (j + .5) * (hi - lo) / m:+.2f}:{landed[g & (val >= lo + j * (hi - lo) / m) & (val < lo + (j + 1) * (hi - lo) / m), k].mean():.0%}" for j in range(m))
        print(f"   tune {t:10s} {w or '-':8s} later by [m] {f(off[:, k], -.08, .08, 8)}   |  speed {f(sp[k] * vmul[:, k], sp[k].item() * .65, sp[k].item() * 1.15)}")
if a.trace:
    S = torch.stack([s[:, env.bq:env.bq + 2] for s in snaps])                       # time, world, xy
    K, Wc = torch.stack(names), torch.stack(wlog)
    for x0 in torch.arange(0.5, a.until, 0.25).tolist():
        hit = S[..., 0] >= x0
        j = hit.float().argmax(0)
        g = hit.any(0)
        idx = torch.arange(n)[g]
        yy, kk, ww = S[j[g], idx, 1], K[j[g], idx], Wc[j[g], idx]
        print(f"   x {x0:5.2f}: y {1000 * yy.median():5.0f} mm (25-75%: {1000 * yy.quantile(.25):.0f} to {1000 * yy.quantile(.75):.0f})  wanted turn {ww[:, 0].median():+.2f} heading {57 * ww[:, 1].median():+.0f}  got here {g.float().mean():.0%}  mostly {NAMES[int(kk.mode().values)]}")
if not a.no_video:
    pickable = (tot == tot.max()) if a.pick == "best" else (tot == tot.median())
    w = int((pickable & (alive if (pickable & alive).any() else pickable)).nonzero()[0])
    Q = torch.stack([s[w] for s in snaps]).numpy()
    L = [NAMES[int(k[w])] for k in names]
    x_end = next((j for j in range(len(Q)) if Q[j][env.bq] > a.until), len(Q) - 1)
    print(f"filming run {w}: {int(tot[w])}/{len(line)} landed")
    Path(a.out).parent.mkdir(exist_ok=True)
    render(load_model("leap_plaza_scene.xml"), Q, L, a.out, cam="park", size=(1280, 720), stop=x_end, caption=f"plaza run, real speed, {int(tot[w])}/{len(line)} tricks")
    print("wrote", a.out)
