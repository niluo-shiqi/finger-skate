"""
Senses a real hand could have, and a brain that skates with them.

The env stays perfect (the coach uses that). `Senses` turns each moment into what the student gets:
  eyes "bad":   board pose, board heading and rail position, all 40 ms late and noisy
  touch "none" | "yesno" | "pad":   pad = contact, 3D force and contact spot, measured in the fingertip's OWN frame
The student remembers its last K moments, because one late blurry snapshot can't say where the board is now.

FeltAgent.act(env.obs) is a drop-in for Agent.act, called exactly once per control step (film.py, park_run.py).
"""
import torch
import torch.nn as nn
import warp as wp
from train_tricks import Agent, load_agent
from tricks_env import qmat, rot2

OWN, BOARD, FEEL, RAIL = 62, 24, 16, 4          # layout of env.obs
PAD = 14
F = OWN + BOARD + RAIL + PAD
LATE, NOISE = 4, 0.05                           # steps of 10 ms; noise as in tricks_env's vision="poor"


def orthogonals(a):
    """same tangent directions as mujoco_warp's contact frame"""
    y, z = torch.zeros_like(a), torch.zeros_like(a)
    y[..., 1], z[..., 2] = 1, 1
    b = torch.where(((a[..., 1] > -0.5) & (a[..., 1] < 0.5))[..., None], y, z)
    b = torch.nn.functional.normalize(b - a * (a * b).sum(-1, keepdim=True), dim=-1)
    return b, torch.linalg.cross(a, b)


class Senses:
    def __init__(self, env, touch="pad", eyes="bad"):
        self.env, self.touch, self.eyes = env, touch, eyes
        self.site_q = wp.to_torch(env.dd.site_xquat)            # w x y z
        self.line = self.off = None

    def pads(self):
        e = self.env
        out = torch.zeros(e.n, PAD, device=e.device)
        if self.touch == "none":
            return out
        out[:, :2] = e.tip_found
        if self.touch == "yesno":
            return out
        R, p = qmat(self.site_q[:, e.tips].reshape(-1, 4)).view(e.n, 2, 3, 3), e.sxpos[:, e.tips]
        S = torch.stack([e.sens[:, e.sadr[k]:e.sadr[k] + 10] for k in ("touch_index", "touch_middle")], 1)
        f, pos, nrm = S[..., 1:4], S[..., 4:7], S[..., 7:10]
        b, c = orthogonals(nrm)
        world = f[..., :1] * nrm + f[..., 1:2] * b + f[..., 2:3] * c
        own = lambda v: torch.einsum("nkij,nki->nkj", R, v)                       # world -> fingertip frame
        f, spot = own(world), own(pos - p) * 50                                  # 2 cm -> 1
        x = torch.cat([torch.sign(f) * torch.log1p(f.abs()), spot], -1)
        x = (x + NOISE * torch.randn_like(x)) * e.tip_found[..., None]            # 5% force, 1 mm
        out[:, 2:] = torch.nan_to_num(x.flatten(1)).clamp(-10, 10)
        return out

    def look(self, o):
        """one moment as the student senses it. Call once per control step."""
        e = self.env
        own, board, rail = o[:, :OWN].clone(), o[:, OWN:OWN + BOARD], o[:, -RAIL:]
        now = torch.cat([board, rail, e.psi[:, None], own[:, 58:59]], -1)
        fresh = e.steps <= 1
        if self.line is None:
            self.line, fresh = now[:, None].repeat(1, LATE + 1, 1), torch.ones_like(fresh)
        self.line = torch.cat([now[:, None], self.line[:, :-1]], 1)
        self.line[fresh] = now[fresh][:, None]
        if self.eyes == "bad":
            seen = self.line[:, LATE] + NOISE * torch.randn_like(now)
            board, psi = seen[:, :BOARD], seen[:, -2]
            rail = seen[:, BOARD:BOARD + RAIL] * rail[:, 3:4]
            railtrick = e.RAIL[e.trick] > 0                                       # that script depends on where the board is
            own[:, 58] = torch.where(railtrick, seen[:, -1], own[:, 58])
        else:
            psi = e.psi
        # everything the hand works out from the heading uses the heading it BELIEVES
        q, qd = e.qpos[:, e.qa], e.qvel[:, e.va]
        c, s = torch.cos(psi), torch.sin(psi)
        own[:, 16:19] = rot2(qd[:, :3], c, -s)
        own[:, 20], own[:, 21] = torch.sin(q[:, 3] - psi), torch.cos(q[:, 3] - psi)
        t = e.target - q
        own[:, 23:25] = rot2(torch.cat([t[:, :2], t[:, :1] * 0], -1), c, -s)[:, :2] * 20
        if self.off is not None:                                                 # remember the move it MEANT, not the corrected one
            own[:, 35:47] = torch.where(fresh[:, None], own[:, 35:47], self.turn(own[:, 35:47], -1))
        self.off = psi - e.psi
        return torch.cat([own, board, rail, self.pads()], -1).clamp(-20, 20), fresh

    def turn(self, a, sign=1):
        """believed heading frame -> true heading frame (sign=-1: back)"""
        sc = self.env.scale[:2]
        v = torch.cat([a[:, :2] * sc, torch.zeros_like(a[:, :1])], -1)
        v = rot2(v, torch.cos(self.off), sign * torch.sin(self.off))[:, :2] / sc
        return torch.cat([v, a[:, 2:]], -1)


class Student(nn.Module):
    """memory -> best guess of the board right now (+ 64 free numbers) -> a copy of the coach, fine-tuned"""
    def __init__(self, K, hid=(1024, 512)):
        super().__init__()
        self.K = K
        self.register_buffer("mean", torch.zeros(F))
        self.register_buffer("std", torch.ones(F))
        self.register_buffer("cm", torch.zeros(OWN + BOARD + FEEL + RAIL))
        self.register_buffer("cs", torch.ones(OWN + BOARD + FEEL + RAIL))
        L, i = [], K * F
        for h in hid:
            L, i = L + [nn.Linear(i, h), nn.ELU()], h
        self.guess = nn.Sequential(*L, nn.Linear(i, BOARD + FEEL + RAIL + 64))
        n = OWN + BOARD + FEEL + RAIL + 64
        self.pi = nn.Sequential(nn.Linear(n, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 12))

    def copy_coach(self, coach):
        with torch.no_grad():
            self.cm[:], self.cs[:] = coach.on.mean, torch.sqrt(coach.on.var + 1e-4)
            for a, b in zip(self.pi, coach.pi):
                if isinstance(a, nn.Linear):
                    a.weight[:] = 0
                    a.weight[:, :b.weight.shape[1]] = b.weight
                    a.bias[:] = b.bias
            self.guess[-1].weight *= 0.01

    def truth(self, o):
        """what a perfect guess would be"""
        return ((o - self.cm) / self.cs).clamp(-8, 8)[:, OWN:]

    def forward(self, mem):                                  # mem [B, K, F], newest first
        x = ((mem - self.mean) / self.std).clamp(-8, 8)
        g = self.guess(x.flatten(1))
        now = mem[:, 0]
        n = lambda v, a, b: ((v - self.cm[a:b]) / self.cs[a:b]).clamp(-8, 8)
        own = n(now[:, :OWN], 0, OWN)
        seen = torch.cat([n(now[:, OWN:OWN + BOARD], OWN, OWN + BOARD), torch.zeros_like(now[:, :FEEL]),
                          n(now[:, OWN + BOARD:OWN + BOARD + RAIL], -RAIL, None)], -1)
        g, free = g[:, :-64] + seen, g[:, -64:]
        return self.pi(torch.cat([own, g, free], -1)), g


class FeltAgent:
    def __init__(self, env, net, touch, eyes="bad"):
        self.env, self.net, self.senses, self.mem = env, net, Senses(env, touch, eyes), None

    def remember(self, o):
        x, fresh = self.senses.look(o)
        if self.mem is None:
            self.mem = x[:, None].repeat(1, self.net.K, 1)
        self.mem = torch.cat([x[:, None], self.mem[:, :-1]], 1)
        self.mem[fresh] = x[fresh][:, None]
        return x, fresh

    @torch.no_grad()
    def act(self, o):
        self.remember(o)
        return self.senses.turn(self.net(self.mem)[0].clamp(-1, 1))


def load_any(path, env):
    """a perfect-senses brain, or one that skates on bad eyes and touch"""
    ck = torch.load(path, map_location=env.device, weights_only=True)
    if "K" not in ck:
        return load_agent(path, env)[0]
    net = Student(ck["K"]).to(env.device)
    net.load_state_dict(ck["student"])
    return FeltAgent(env, net, ck["touch"])
