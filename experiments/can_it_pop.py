"""Can the hand pop the board at all? Cross-entropy search over open-loop finger motions, thousands of worlds at once."""
import sys, torch, math
from tricks_env import *
torch.manual_seed(0)
N=4096
env=TricksEnv(N,tricks=["ollie"],auto_command=False)
allm=torch.ones(N,dtype=torch.bool,device="cuda")
def settle(dx):
    env.reset_idx(allm); env.psi[:]=0
    q=env.qpos0.repeat(N,1).clone(); q[:,env.qa[0]]=dx
    env.qpos[:]=q; env.qvel[:]=0; env.ctrl[:]=env.ctrl0; env.target[:]=q[:,env.qa]; env.flipped[:]=0
    env.command(allm,0); env.v_cmd[:]=0; env._measure(first=allm)
    a=torch.zeros(N,12,device="cuda"); a[:,2]=-0.15
    for _ in range(15): env.step(a)
for dx in (0.0,-0.03,-0.04):
    KN,ST=9,4                      # 9 knots x 4 steps = 0.36 s
    mu=torch.zeros(KN,12,device="cuda"); sd=torch.full((KN,12),0.8,device="cuda")
    best=-1e9
    for gen in range(40):
        settle(dx)
        x0=env.bpos[:,0].clone(); tips0=env.tip_b[0].clone()
        A=(mu+sd*torch.randn(N,KN,12,device="cuda")).clamp(-1,1); A[0]=mu.clamp(-1,1)
        hi=torch.zeros(N,device="cuda"); cost=torch.zeros(N,device="cuda"); tail=torch.zeros(N,device="cuda")
        alive=torch.ones(N,device="cuda")
        for t in range(KN*ST+10):
            a=A[:,t//ST] if t<KN*ST else torch.zeros(N,12,device="cuda")
            _,_,_,done,_,_=env.step(a)
            alive*=(~done).float()
            air=(env.wheel_dn.sum(-1)==0)&(env.scrape<.5)
            hi=torch.maximum(hi,alive*air*env.clear*(env.up>0.6)); tail=torch.maximum(tail,alive*env.pitch.clamp(0,.5))
            cost+=alive*(env.knuckle+env.side)*0.02
        score=hi*1000+tail*10-cost*10+5*alive
        top=score.topk(128).indices
        mu=.2*mu+.8*A[top].mean(0); sd=(.2*sd+.8*A[top].std(0)).clamp(min=.1)
    i=top[0]
    print(f"hand shift {dx*1000:.0f}mm (tips x {tips0[0,0]*1000:.0f},{tips0[1,0]*1000:.0f} mm): best clearance {hi[i]*1000:.1f} mm, elite mean {hi[top].mean()*1000:.1f} mm, nose-up {tail[i]:.2f} rad, illegal {cost[i]/.02:.0f} steps, alive {alive[i].item()}",flush=True)
    torch.save(A[i],f"_cem_{int(-dx*1000)}.pt")
