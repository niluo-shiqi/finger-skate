"""One clip per trick: real speed, then the same attempt in 5x slow motion. Films world 0 (no cherry-picking) and
reports the landing rate over all worlds.   python film_all.py <checkpoint> <out dir> trick trick ..."""
import sys, json
from pathlib import Path
import imageio, torch, numpy as np
from PIL import Image
from film import parse_line, render, rollout
from train_tricks import load_agent
from tricks_env import NAMES, TricksEnv, load_model
ck, out, tricks = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
out.mkdir(parents=True, exist_ok=True)
env = TricksEnv(1024, tricks=["ollie"], seed=7)
ag, _ = load_agent(ck, env)
m = load_model()
res = {}
for nm in tricks:
    line = "cruise:1:0.5 cruise:2:0.6:1.3 cruise:2:0.6:-1.3 cruise:1:0.6" if nm == "carve" else f"cruise:1:0.5 {nm} cruise:0.8:0.5"
    qs, lab, r, alive = rollout(env, ag, parse_line(line))
    rate = r[0][1].float().mean().item() if r else alive.float().mean().item()
    ok0 = bool(r[0][1][0]) if r else bool(alive[0])
    res[nm] = dict(rate=rate, filmed_world_landed=ok0)
    print(f"{nm}: {rate:.1%} of 1024 worlds; filmed world landed: {ok0}", flush=True)
    q, size = qs[:, 0], (960, 540)
    fr = render(m, q, lab, None, cam="three" if nm == "carve" else "side", size=size, caption="real speed")
    if r:
        i0 = lab.index(nm)
        air = nm not in ("manual", "nosemanual")
        fr += render(m, q, lab, None, cam="side", slow=5 if air else 2, start=i0 + (30 if air else 0), stop=i0 + (90 if nm != "grind" else 170) if air else len(q) - 40,
                     size=size, caption=f"{5 if air else 2}x slow motion")
    imageio.mimsave(out / f"{nm}.mp4", fr, fps=50, quality=8, macro_block_size=4)
    S = Image.new("RGB", (1920, 810))
    pick = np.linspace(len(q) // 2, len(fr) - 1, 12).astype(int) if not r else np.linspace(len(fr) - len(fr) // 2, len(fr) - 1, 12).astype(int)
    for k, j in enumerate(pick):
        S.paste(Image.fromarray(fr[min(j, len(fr) - 1)]).resize((480, 270)), (480 * (k % 4), 270 * (k // 4)))
    S.save(out / f"{nm}.png")
(out / "rates.json").write_text(json.dumps(res, indent=1))
