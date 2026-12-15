"""Does it turn when told to? Nose-first vs tail-first."""
import sys; sys.path.insert(0,'.')
import torch
from tricks_env import *
from train_tricks import load_agent
env=TricksEnv(1400,tricks=["ollie"],auto_command=False,seed=5); n=env.n; every=torch.ones(n,dtype=torch.bool,device="cuda")
W=torch.tensor([-1.2,-.8,-.4,0,.4,.8,1.2],device="cuda").repeat_interleave(n//7)
for ck in sys.argv[1:]:
  ag,_=load_agent(ck,env)
  for tail in (False,True):
    env.reset_idx(every); env.qvel[:]=0; env.command(every,0); env.v_cmd[:]=.6; env.w_cmd[:]=0; env._measure(first=every)
    if tail:
        w,x,y,z=env.qpos[:,env.bq+3:env.bq+7].unbind(-1); env.qpos[:,env.bq+3:env.bq+7]=torch.stack([-z,-y,x,w],-1); env.flipped[:]=1; wp.capture_launch(env._kin_graph); env._measure(first=every)
    o=env._obs()[0]; acc=torch.zeros(n,device="cuda"); alive=every.clone(); 
    with torch.no_grad():
        for i in range(260):
            if i==80: env.w_cmd[:]=W; env._measure(); o=env._obs()[0]
            o,_,_,d,_,_=env.step(ag.act(o)); alive&=~d
            if i>=110: acc+=env.w_yaw/150
    print(ck,"tail-first" if tail else "nose-first","alive",f"{alive.float().mean():.0%}"," ".join(f"{w:+.1f}->{acc[W==w].median():+.2f}" for w in W.unique().tolist()))
