"""Where does it go during and after a manual? Same steering rule as park_run, on flat ground."""
import sys; sys.path.insert(0,'.')
import torch
from tricks_env import *
from train_tricks import load_agent
env=TricksEnv(512,tricks=["ollie"],auto_command=False,seed=5); ag,_=load_agent(sys.argv[1],env); n=env.n; every=torch.ones(n,dtype=torch.bool,device="cuda")
for nm,steer in (("manual",True),("manual",False),("nosemanual",True)):
  for tail in (False,True):
    env.reset_idx(every); env.qvel[:]=0; env.command(every,0); env.v_cmd[:]=.6; env.w_cmd[:]=0; env._measure(first=every)
    if tail:
        w,x,y,z=env.qpos[:,env.bq+3:env.bq+7].unbind(-1); env.qpos[:,env.bq+3:env.bq+7]=torch.stack([-z,-y,x,w],-1); env.flipped[:]=1; wp.capture_launch(env._kin_graph); env._measure(first=every)
    o=env._obs()[0]
    out=[]
    with torch.no_grad():
        for i in range(520):
            if i==100: p0=env.bpos.clone(); h0=env.psi.clone()
            if i>=100:
                d=env.bpos-p0; c,s=torch.cos(h0),torch.sin(h0); X=c*d[:,0]+s*d[:,1]; Y=-s*d[:,0]+c*d[:,1]; H=torch.atan2(torch.sin(env.psi-h0),torch.cos(env.psi-h0))
                want=torch.atan2(-Y,torch.full_like(Y,.35)); err=torch.atan2(torch.sin(want-H),torch.cos(want-H))
                env.w_cmd=torch.where(env.trick==0,(3*err).clamp(-1.2,1.2),(2*err).clamp(-.6,.6) if steer else 0*err)
                if i%35==30: out.append(f"{X.median():.2f}m:{1000*Y.median():.0f}mm/{57*H.median():.0f}deg/w{env.w_yaw.median():.1f}of{env.w_cmd.median():.1f}{'*' if env.trick[0]>0 else ''}")
            if i==110: env.start(every,nm)
            env._measure(); o=env.step(ag.act(env._obs()[0]))[0]
    print(nm,"steered" if steer else "straight","tail-first" if tail else "nose-first"," ".join(out))
