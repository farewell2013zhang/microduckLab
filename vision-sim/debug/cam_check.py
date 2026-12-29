import sys; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,track_sim as T
m=T.build_model(T.RED); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
print('fovy',m.cam_fovy[h.cam],'K f',h.K[0,0],'cam_sensorsize',getattr(m,'cam_sensorsize',None) is not None and m.cam_sensorsize[h.cam],'intrinsic',m.cam_intrinsic[h.cam] if hasattr(m,'cam_intrinsic') else None)
print('expected fovy from K',np.degrees(2*np.arctan(180/h.K[1,1])))
errs=[]
c=d.cam_xpos[h.cam].copy(); R=h.R()
for dx,dy in ((0,0),(.3,0),(-.3,0),(0,.15),(0,-.15),(.4,.12),(-.4,-.12),(.25,-.15)):
    p=c+R@np.array([dx,dy,-1.0])*1.0
    d.mocap_pos[1]=p; mujoco.mj_forward(m,d); im=h.rgb().astype(int)
    mask=(im[...,0]>im[...,1]+60)&(im[...,0]>im[...,2]+60)
    ys,xs=np.nonzero(mask); u,v,_=h.project(p); print(dx,dy,'project',round(u,1),round(v,1),'seen',round(xs.mean(),1) if len(xs) else None,round(ys.mean(),1) if len(ys) else None,'px',len(xs)); 
    if len(xs): errs.append((xs.mean()-u,ys.mean()-v))
print(np.round(errs,1).tolist())
