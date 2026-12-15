"""How bouncy is the tail? Hold the board nose-up, drop it on its tail, compare speed before and after."""
import sys; sys.path.insert(0,".")
import mujoco, numpy as np
from tricks_env import load_model
for snap in (1.0,0.5,0.3,0.15):
    m=load_model(snap=snap); m.opt.gravity[:]=0; d=mujoco.MjData(m)
    b=m.jnt_qposadr[m.joint("board_free").id]; v=m.jnt_dofadr[m.joint("board_free").id]
    d.qpos[m.jnt_qposadr[m.joint("wrist_z").id]]=0.3; d.ctrl[m.actuator("wrist_z").id]=.3
    p=np.pi/2; d.qpos[b:b+3]=[.5,0,.09]; d.qpos[b+3:b+7]=[np.cos(p/2),0,-np.sin(p/2),0]; d.qvel[v+2]=-.7
    for _ in range(80): mujoco.mj_step(m,d)
    print(f"snap {snap}: 0.70 m/s down -> {d.subtree_linvel[m.body('board').id][2] if 0 else d.qvel[v+2]:.2f} m/s up (bounce {d.qvel[v+2]/.7:.0%})")
