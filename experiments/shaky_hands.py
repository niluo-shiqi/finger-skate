"""Replay the searched tricks with random shaking added. How precise does a pop have to be?"""
import sys; sys.path.insert(0,".")
import torch
import search_demos as S
from tricks_env import *
N=2048
env=TricksEnv(N,tricks=["ollie"],auto_command=False); every=torch.ones(N,dtype=torch.bool,device="cuda")
for nm in ("ollie","shuvit","kickflip"):
    D=torch.load(f"demos/{nm}.pt",weights_only=True); k=int((D["t"]==D["t"][0]).sum()); T=int((env.TOTAL[NAMES.index(nm)].item()-S.T_START)/.01)+1
    A=[]   # demo number 0: pick its action at each step by nearest time
    for i in range(T):
        j=((D["t"]-(S.T_START+i*.01)).abs()<.004).nonzero()[:,0]; A.append(D["act"][j[0]].cuda() if len(j) else torch.zeros(12,device="cuda"))
    for sd in (0,.05,.1,.2,.3,.45):
        S.start(env,every); env.start(every,nm); env.t[:]=S.T_START; wp.capture_launch(env._kin_graph); env._measure(first=every); env._obs()
        R=torch.zeros(N,device="cuda"); al=torch.ones(N,device="cuda"); mz=torch.zeros(N,device="cuda")
        for i in range(T):
            _,_,r,d,_,_=env.step(A[i]+sd*torch.randn(N,12,device="cuda")); R+=r*al; al*=(~d).float(); mz=torch.maximum(mz,env.maxz*al)
        print(f"{nm:9s} noise {sd:4.2f}: score {R.mean():.0f} (best 5% {R.topk(N//20).values.mean():.0f}) height {1000*mz.mean():.0f}mm airborne {(mz>.01).float().mean():.0%} survived {al.mean():.0%}",flush=True)
