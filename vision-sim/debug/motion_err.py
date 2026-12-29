import sys; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,track_sim as T
from ego_motion import EgoMotion
from tracker import homography
m=T.build_model(T.RED); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d)
h=T.Head(m,d); mujoco.mj_forward(m,d); rng=np.random.default_rng(0); ego=EgoMotion(h.K); S=np.diag([1.,-1,-1])
c=np.float32([[[0,0]],[[639,0]],[[0,359]],[[639,359]],[[320,180]]]); Rp=h.R(); Cp=d.cam_xpos[h.cam].copy(); eg=[];ef=[];tmag=[];rmag=[]
for k in range(120):
    t=k/15; d.mocap_pos[1]=T.approach(t); mujoco.mj_forward(m,d)
    rgb=h.rgb(); rgb=np.clip(rgb.astype(float)+rng.normal(0,3,rgb.shape),0,255).astype(np.uint8); g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    R=h.R(); rel=S@R.T@Rp@S; noisy=T.rotvec_matrix(rng.normal(0,T.GYRO_NOISE/np.sqrt(15),3))@rel
    tv=S@R.T@(Cp-d.cam_xpos[h.cam]); Rp=R; Cp=d.cam_xpos[h.cam].copy()
    ego.update(g,noisy,tv+rng.normal(0,.002,3))
    true=homography(h.K,rel); gy=homography(h.K,noisy)
    if ego.H_step is not None and k>2:
        a=lambda H:np.linalg.norm(cv2.perspectiveTransform(c,H)-cv2.perspectiveTransform(c,true),axis=2).max()
        eg.append(a(gy)); ef.append(a(ego.H_step)); tmag.append(np.linalg.norm(tv)*1000); rmag.append(np.degrees(np.linalg.norm(cv2.Rodrigues(rel)[0])))
    ego.roll_baseline(g)
    h.target=h.home+np.array([.15*np.sin(1.1*t),.45*np.sin(.7*t)])
    for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
print('px error vs true rotation: gyro median %.2f p95 %.2f | image-corrected median %.2f p95 %.2f'%(np.median(eg),np.percentile(eg,95),np.median(ef),np.percentile(ef,95)))
print('per-frame rotation deg median %.2f max %.2f; translation mm median %.1f max %.1f'%(np.median(rmag),max(rmag),np.median(tmag),max(tmag)))
