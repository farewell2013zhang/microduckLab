import sys; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,heldout as H,track_sim as T
from carried_mask import CarriedMask
from edge_regions import closed_regions
S=np.diag([1.,-1,-1]); name='wood_circle'; p,edit,kind,rgba,size,change=H.WORLDS[name]
m=T.build_model(rgba,edit); geom=H.set_target(m,kind,rgba,size); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
seg=mujoco.Renderer(m,height=360,width=640); seg.enable_segmentation_rendering(); rng=np.random.default_rng(300)
Rp=None;cm=None;prev_c=None
for k in range(24):
    t=k/15; d.mocap_pos[1]=T.SCENARIOS[p](t); mujoco.mj_forward(m,d)
    rgb=np.clip(h.rgb().astype(np.float32)+rng.normal(0,3,(360,640,3)),0,255).astype(np.uint8); g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    seg.update_scene(d,camera=h.cam); s=seg.render(); truth=(s[...,0]==geom)&(s[...,1]==mujoco.mjtObj.mjOBJ_GEOM)
    R=h.R(); rel=np.eye(3) if Rp is None else S@R.T@Rp@S; Rp=R; HH=h.K@rel@np.linalg.inv(h.K)
    ys,xs=np.nonzero(truth); c=np.array([xs.mean(),ys.mean()])
    if cm is None: cm=CarriedMask(truth.copy()); cm.previous=g; mask=truth
    else:
        tf=c-cv2.perspectiveTransform(prev_c[None,None].astype(np.float64),HH)[0,0]
        regs=closed_regions(rgb); bm=cm.mask.copy()
        fit=cm.fit_outline(g,HH)
        mask=cm.update(g,HH,regs)
        ys2,xs2=np.nonzero(mask); mc=np.array([xs2.mean(),ys2.mean()]) if len(ys2) else c*0
        print(k,'true flow',np.round(tf,1),'fit',None if fit is None else fit.tolist(),'used',np.round(cm.flow,1),'area mask',int(mask.sum()),'truth',int(truth.sum()),'centre err',round(float(np.hypot(*(mc-c))),1),'regions',len(regs))
    prev_c=c
    h.target=h.home+np.array([.08*np.sin(.7*t),.25*np.sin(.5*t)])
    for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
