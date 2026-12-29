import sys; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,track_sim as T
from background import BackgroundLayer
S=np.diag([1.,-1,-1]); m=T.build_model(T.RED); rng=np.random.default_rng(0); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
bg=BackgroundLayer(h.K); Rp=h.R(); Cp=d.cam_xpos[h.cam].copy(); out=[]; rows=[]
for k in range(70):
    t=k/15; x=T.fast(t); d.mocap_pos[1]=x; mujoco.mj_forward(m,d)
    rgb=h.rgb().astype(float)+rng.normal(0,3,(360,640,3)); g=cv2.cvtColor(np.clip(rgb,0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY); R=h.R()
    rel=S@R.T@Rp@S; tv=S@R.T@(Cp-d.cam_xpos[h.cam]); n=S@Rp.T@np.array([0,0,-1.]); H0=float(Cp[2]); Rp=R; Cp=d.cam_xpos[h.cam].copy()
    if len(sys.argv)>1: rel=T.rotvec_matrix(rng.normal(0,T.GYRO_NOISE/np.sqrt(15),3))@rel
    bg.update(g,rel,tv,n,H0)
    if bg.ready and k%6==0:
        u,v,vis=h.project(x)
        if vis:
            D=bg.difference(); xx,yy=int(u/2),int(v/2); rows.append((k,xx,yy,round(float(D[max(0,yy-5):yy+5,max(0,xx-5):xx+5].mean()),1),round(float(D.mean()),1)))
    if k in (24,48):
        D=np.clip(bg.difference()*3,0,255).astype(np.uint8)
        out.append(cv2.hconcat([cv2.rotate(a,cv2.ROTATE_90_CLOCKWISE) for a in (bg.current.astype(np.uint8),bg.model.astype(np.uint8),D)]))
    h.target=h.home+np.array([.1*np.sin(.9*t),.3*np.sin(.6*t)])
    for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
cv2.imwrite('debug/bg.png',cv2.hconcat(out))
print(rows)
