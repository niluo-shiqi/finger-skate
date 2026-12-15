"""How far does the board travel from 'trick called' to the top of its jump (and the pop), and how tall a thing can it clear there?"""
import sys; sys.path.insert(0,'.')
import torch
from tricks_env import *
from train_tricks import load_agent
env=TricksEnv(1024,tricks=["ollie"],auto_command=False,seed=5); ag,_=load_agent(sys.argv[1],env); n=env.n; every=torch.ones(n,dtype=torch.bool,device="cuda")
for nm in ("ollie","kickflip","shuvit","grind"):
    env.reset_idx(every); env.qvel[:]=0; env.command(every,0); env.v_cmd[:]=torch.linspace(.3,.8,n,device="cuda"); env.w_cmd[:]=0; env._measure(first=every); o=env._obs()[0]
    with torch.no_grad():
        for _ in range(250): o=env.step(ag.act(o))[0]
        v0=env.v_h[:,0].clone(); p0=env.bpos.clone(); psi0=env.psi.clone()
        env.start(every,nm); env._measure(); o=env._obs()[0]
        X,C,Y=[],[],[]
        for i in range(95):
            o=env.step(ag.act(o))[0]; d=env.bpos-p0; c,s=torch.cos(psi0),torch.sin(psi0)
            X.append(c*d[:,0]+s*d[:,1]); Y.append(-s*d[:,0]+c*d[:,1]); C.append(env.clear.clone())
    X,Y,C=torch.stack(X),torch.stack(Y),torch.stack(C)
    top=C.argmax(0); xt=X.gather(0,top[None])[0]
    up=C>.015; first=up.float().argmax(0); last=94-up.flip(0).float().argmax(0)
    x1,x2=X.gather(0,first[None])[0],X.gather(0,last[None])[0]
    A=torch.stack([torch.ones(n,device="cuda"),v0],1); g=up.any(0)
    fit=torch.linalg.lstsq(A[g],xt[g,None]).solution[:,0]
    for b in range(5):
        m=slice(b*n//5,(b+1)*n//5); print(f"{nm} v_cmd~{.35+.1*b:.2f} real v {v0[m].median():.2f} top at {100*xt[m].median():.1f}cm (spread {100*xt[m].std():.1f}) t {top[m].float().median()/100:.2f} height {1000*C.max(0).values[m].median():.0f}mm  wheels >15mm from {100*x1[m].median():.0f} to {100*x2[m].median():.0f}cm  sideways at pop {1000*Y[48][m].median():.0f}mm at top {1000*Y[60][m].median():.0f}mm old guess {100*(v0[m].median()*(.5+.5*env.TF[NAMES.index(nm)])):.0f}cm")
    print(f"{nm} FIT top = {fit[0]:.3f} + {fit[1]:.3f} v")
