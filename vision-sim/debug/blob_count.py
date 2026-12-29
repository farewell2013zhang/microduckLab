import sys; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,track_sim as T
from background import BackgroundLayer, SCALE
S=np.diag([1.,-1,-1])
for thr in (14,20,28):
    m=T.build_model(T.RED); rng=np.random.default_rng(0); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
    bg=BackgroundLayer(h.K); Rp=h.R(); Cp=d.cam_xpos[h.cam].copy(); c=[]; move=[]
    for k in range(90):
        t=k/15; d.mocap_pos[1]=T.parked(t); mujoco.mj_forward(m,d)
        rgb=h.rgb().astype(float)+rng.normal(0,3,(360,640,3)); g=cv2.cvtColor(np.clip(rgb,0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY); R=h.R()
        rel=T.rotvec_matrix(rng.normal(0,T.GYRO_NOISE/np.sqrt(15),3))@(S@R.T@Rp@S); tv=S@R.T@(Cp-d.cam_xpos[h.cam])+rng.normal(0,.002,3); n=S@Rp.T@np.array([0,0,-1.]); H0=float(Cp[2]); Rp=R; Cp=d.cam_xpos[h.cam].copy()
        bg.update(g,rel,tv,n,H0)
        if bg.ready: c.append(len(bg.blobs(threshold=thr)))
        h.target=h.home+np.array([.15*np.sin(1.1*t),.45*np.sin(.7*t)])
        for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
    print('thr',thr,'static scene blobs per frame median',np.median(c),'p90',np.percentile(c,90),'max',max(c))
