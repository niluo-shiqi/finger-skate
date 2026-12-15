"""Replay the searched flips with steady hands and judge them rule by rule."""
import sys; sys.path.insert(0,".")
import torch
import search_demos as S
from tricks_env import *
env=TricksEnv(64,tricks=["ollie"],auto_command=False); every=torch.ones(64,dtype=torch.bool,device="cuda")
for nm in ("kickflip","heelflip"):
    D=torch.load(f"demos/{nm}.pt",weights_only=True); t=D["t"]; k=int((t==t[0]).sum()); ki=NAMES.index(nm)
    T=int((env.TOTAL[ki].item()-S.T_START)/.01)+1
    e=(t>env.TOTAL[ki].item()-.03)
    print(nm,"demos",k,"end roll",D["acc"][e,0].mean().item(),"height",D["maxz"][e].mean().item())
    # state of tips + board through the best demo
    S.start(env,every); env.start(every,nm); env.t[:]=S.T_START; wp.capture_launch(env._kin_graph); env._measure(first=every); env._obs()
    for i in range(T-1):
        j=((t-(S.T_START+i*.01)).abs()<.004).nonzero()[:,0]
        a=D["act"][j[0]].cuda() if len(j) else torch.zeros(12,device="cuda")
        env.step(a.expand(64,12))
        if i%4==0: print(f"  t {env.t[0]:.2f} roll {env.roll_now[0]:5.2f} want {env.ref_now[2][0]:5.2f} z {1000*(env.bpos[0,2]-REST_Z):4.0f} want {1000*env.ref_now[0][0]:3.0f} tips b idx {[int(x*1000) for x in env.tip_b[0,0]]} mid {[int(x*1000) for x in env.tip_b[0,1]]} top {env.on_top[0].tolist()} wheels {int(env.wheel_dn[0].sum())} scrape {int(env.scrape[0])} dirty {int(env.dirty[0])} maxz {1000*env.maxz[0]:.0f} knuckle {int(env.knuckle[0])}")
