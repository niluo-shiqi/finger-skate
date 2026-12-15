"""Does grip tape matter? Same ollie search, same seeds, only fingertip friction changes."""
import sys; sys.path.insert(0, ".")
import torch
import search_demos as S
from tricks_env import TricksEnv
def run(grip, twist, seed):
    torch.manual_seed(seed)
    env = TricksEnv(2048, tricks=["ollie"], auto_command=False, grip=grip, twist=twist)
    return S.search(env, "ollie", gens=45, seed=seed, save=False)
for grip, twist in ((0.25, True), (0.5, True), (1.0, False), (1.0, True), (1.5, True), (2.0, True)):
    out = [run(grip, twist, s) for s in (0, 1)]
    print(f"GRIP {grip} twist {twist}: " + " | ".join(f"height {h:.0f}mm nose {p:.2f} landed {l:.0%} score {s:.0f}" for h, p, l, s in out), flush=True)
