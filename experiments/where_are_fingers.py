import sys; sys.path.insert(0,'.')
import torch
from tricks_env import *
from train_tricks import load_agent
run,nm=sys.argv[1],sys.argv[2]
env=TricksEnv(512,tricks=["ollie"],auto_command=False); ag,_=load_agent(run,env); every=torch.ones(512,dtype=torch.bool,device="cuda")
env.reset_idx(every); env.qvel[:]=0; env.command(every,0); env.v_cmd[:]=.4; env.w_cmd[:]=0; env._measure(first=every); o=env._obs()[0]
with torch.no_grad():
    for _ in range(100): o=env.step(ag.act(o))[0]
    env.start(every,nm); env._measure(); o=env._obs()[0]
    for i in range(int(env.TOTAL[NAMES.index(nm)].item()*100)-1):
        o,_,r,d,_,_=env.step(ag.act(o))
        if i%4==3 and i>40:
            b=(env.tip_b.median(0).values*1000).int().tolist()
            print(f"t {env.t[0]:.2f} roll {env.roll_now.median():.2f} want {env.ref_now[2][0]:.2f} z {1000*(env.bpos[:,2]-REST_Z).median():.0f} idx {b[0]} mid {b[1]} touch {env.tip_found.mean(0).tolist()} top {env.on_top.mean(0).tolist()} knuckle {env.knuckle.mean():.2f} hand_board {env.sens[:,env.sadr['hand_board']].mean():.1f} tip floor z {1000*env.sxpos[:,env.tips,2].median():.0f} r {r.mean():.1f}")
