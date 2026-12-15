import torch,sys
import search_demos as S
from tricks_env import *
from train_tricks import load_agent
env=TricksEnv(1024,tricks=["ollie"],auto_command=False); ag,_=load_agent(""+sys.argv[1]+"",env)
every=torch.ones(1024,dtype=torch.bool,device="cuda")
for nm in ("ollie","shuvit","kickflip"):
    for noise in (0,1):
        S.start(env,every); env.start(every,nm); env.t[:]=S.T_START; wp.capture_launch(env._kin_graph); env._measure(first=every); o=env._obs()[0]
        T=int((env.TOTAL[NAMES.index(nm)].item()-S.T_START)/.01)+1; seg=[0,0,0]; al=torch.ones(1024,device="cuda"); mp=torch.zeros(1024,device="cuda"); mv=mp.clone(); mz=mp.clone(); sat=0
        with torch.no_grad():
            for i in range(T):
                t0=env.t[0].item(); a=ag.dist(o).sample() if noise else ag.act(o)
                if .42<t0<.52: sat+=(a.abs()>1).float().mean().item()/10
                o,_,r,d,_,_=env.step(a); k=0 if t0<T_POP-T_WIND else (1 if t0<T_POP+env.TF[NAMES.index(nm)].item()+.03 else 2)
                seg[k]+=(r*al).mean().item(); al*=(~d).float(); mp=torch.maximum(mp,env.pitch); mv=torch.maximum(mv,env.v_h[:,2]); mz=torch.maximum(mz,env.maxz)
        print(f"{nm} noise{noise}: before {seg[0]:.0f} flight {seg[1]:.0f} after {seg[2]:.0f} total {sum(seg):.0f} alive {al.mean():.2f} pitch {mp.mean():.2f} vz mean {mv.mean():.2f} max {mv.max():.2f} maxz {1000*mz.mean():.1f}/{1000*mz.max():.0f}mm saturated {sat:.2f}")

