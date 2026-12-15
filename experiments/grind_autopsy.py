"""How does the grind go wrong? Where along the rail, how high, locked or not, median over 512 worlds."""
import sys; sys.path.insert(0,'.')
import torch
from tricks_env import *
from train_tricks import load_agent
env=TricksEnv(512,tricks=["ollie"],auto_command=False); ag,_=load_agent(sys.argv[1],env); every=torch.ones(512,dtype=torch.bool,device="cuda"); G=NAMES.index("grind")
env.reset_idx(every); env.qvel[:]=0; env.command(every,0); env.v_cmd[:]=.6; env.w_cmd[:]=0; env._measure(first=every); o=env._obs()[0]
with torch.no_grad():
    for _ in range(100): o=env.step(ag.act(o))[0]
    env.start(every,"grind"); env._measure(); o=env._obs()[0]
    n=int(env.TOTAL[G].item()*100)-1
    print(f"TF {env.TF[G]:.2f} TOTAL {env.TOTAL[G]:.2f} Z_GRIND {Z_GRIND*1000:.0f}mm")
    for i in range(n):
        o,_,r,d,_,_=env.step(ag.act(o))
        if i%5==4 and i>35:
            al,ac=env.rail_rel()
            print(f"t {env.t[0]:.2f} along {100*al.median():.0f}cm across {1000*ac.median():.0f}mm (spread {1000*ac.std():.0f}) v {env.v_h[:,0].median():.2f} z {1000*(env.bpos[:,2]-REST_Z).median():.0f} want {1000*env.ref_now[0].median():.0f} trucks {env.on_rail.mean():.2f} both {(env.on_rail>1.5).float().mean():.2f} wheels {env.wheel_dn.sum(-1).mean():.1f} yaw {env.psi.std():.2f} up {env.up.median() if hasattr(env,'up') else 0:.2f} grind_t {env.grind_t.median():.2f} r {r.mean():.1f}")
