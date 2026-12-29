import sys; sys.path.insert(0,'.')
import numpy as np, mujoco, cv2, track_sim as T
m=T.build_model(T.RED); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos
d.mocap_pos[0]=T.circle(0); mujoco.mj_forward(m,d)
h=T.Head(m,d); mujoco.mj_forward(m,d)
print('cam pos',d.cam_xpos[h.cam].round(3),'forward',(-h.R()[:,2]).round(3),'right',h.R()[:,0].round(3),'up',h.R()[:,1].round(3))
print('home',h.home.round(3)); print('project target',h.project(T.circle(0)))
cv2.imwrite('debug/f0.png',cv2.cvtColor(h.rgb(),cv2.COLOR_RGB2BGR))
# control only: feed the true direction
for name,p in T.SCENARIOS.items():
    d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h.target=h.home.copy(); e=[]
    for k in range(180):
        x=p(k/15); d.mocap_pos[0]=x; mujoco.mj_forward(m,d)
        r=x-d.cam_xpos[h.cam]; r/=np.linalg.norm(r)
        e.append(np.degrees(np.arccos(np.clip(r@(-h.R()[:,2]),-1,1))))
        h.steer(r)
        for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
    print(name,'gaze err start %.1f mid %.1f end %.1f'%(e[0],np.median(e[60:]),e[-1]), 'q',[round(float(d.qpos[a]),2) for a in h.qadr])
