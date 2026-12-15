"""Heelflip success by speed, and nose-first vs tail-first."""
import sys; sys.path.insert(0,'.')
import torch
from tricks_env import *
from train_tricks import load_agent
env=TricksEnv(2048,tricks=["ollie"],auto_command=False,seed=5); n=env.n; every=torch.ones(n,dtype=torch.bool,device="cuda")
for ck in sys.argv[2:]:
    ag,_=load_agent(ck,env)
    for nm in sys.argv[1].split(","):
        env.reset_idx(every); env.qvel[:]=0; env.command(every,0); env.v_cmd[:]=torch.linspace(.2,.8,n,device="cuda"); env.w_cmd[:]=0; env._measure(first=every)
        env.flipped[:]=(torch.arange(n,device="cuda")%2).float(); odd=env.flipped>.5
        w,x,y,z=env.qpos[odd,env.bq+3:env.bq+7].unbind(-1); env.qpos[odd,env.bq+3:env.bq+7]=torch.stack([-z,-y,x,w],-1)   # really turn the board around
        wp.capture_launch(env._kin_graph); env._measure(first=every); o=env._obs()[0]; alive=every.clone(); ok=~every
        with torch.no_grad():
            for i in range(200+int(env.TOTAL[NAMES.index(nm)]*100)+2):
                if i==200: env.start(every,nm); env._measure(); o=env._obs()[0]
                o,_,_,d,_,_=env.step(ag.act(o)); ok|=(env.last_done>0)&alive; alive&=~d
        odd=torch.arange(n,device="cuda")%2==1
        print(nm,ck," ".join(f"v{.26+.12*b:.2f}: nose {ok[b*n//5:(b+1)*n//5][~odd[b*n//5:(b+1)*n//5]].float().mean():.0%} tail {ok[b*n//5:(b+1)*n//5][odd[b*n//5:(b+1)*n//5]].float().mean():.0%}" for b in range(5)))
