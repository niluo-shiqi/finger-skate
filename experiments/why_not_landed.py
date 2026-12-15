import sys; sys.path.insert(0,'.')
import torch,sys
from tricks_env import *
from train_tricks import load_agent
env=TricksEnv(512,tricks=["ollie"],auto_command=False); ag,_=load_agent(f"runs_gpu/{sys.argv[1]}/last.pt",env); every=torch.ones(512,dtype=torch.bool,device="cuda")
for nm in sys.argv[2].split(","):
    env.reset_idx(every); env.qvel[:]=0; env.command(every,0); env.v_cmd[:]=.4; env.w_cmd[:]=0; env._measure(first=every); o=env._obs()[0]; al=every.clone()
    with torch.no_grad():
        for _ in range(100): o,_,_,d,_,_=env.step(ag.act(o)); al&=~d
        env.start(every,nm); env._measure(); o=env._obs()[0]
        for i in range(int(env.TOTAL[NAMES.index(nm)].item()*100)-2):
            o,_,_,d,_,_=env.step(ag.act(o)); al&=~d
    k=env.trick; f=lambda x:f"{(x&al).float().mean():.0%}"
    print(nm,"alive",f(al),"wheels>=3",f(env.wheel_dn.sum(-1)>=3),"upright",f(env.up>.95),"finger on",f(env.on_top.sum(-1)>=1),"noscrape",f(env.scrape<.5),
      "\n   roll err",f((env.acc[:,0]-env.FLIP[k]).abs()<.5),f"(median {env.acc[:,0].median():.2f})","spin err",f((env.acc[:,2]-env.spin_ref).abs()<.5),f"(median acc {env.acc[:,2].median():.2f} ref {env.spin_ref.median():.2f}, pending {env.relabel_pending.float().mean():.2f})","high",f(env.maxz>.45*env.H[k]),"clean",f(env.dirty<3),f"dirty median {env.dirty.median():.0f}","ALL",f(env._success()))

