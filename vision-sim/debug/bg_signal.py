import sys,time; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,track_sim as T
from background import BackgroundLayer
S=np.diag([1.,-1,-1])
res={}
def add(k,c,d):
    res.setdefault(k,[]).append((np.nan if c is None else c,d))
ms=[]
for name,col,seeds in (('circle',T.RED,(0,1)),('fast',T.RED,(0,1)),('rolling',T.RED,(0,1)),('crossing',T.RED,(0,1)),('approach',T.RED,(0,)),('low_contrast',T.TARGET_RGBA['low_contrast'],(0,1))):
  for s in seeds:
    m=T.build_model(col); rng=np.random.default_rng(s); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
    bg=BackgroundLayer(h.K); Rp=h.R(); Cp=d.cam_xpos[h.cam].copy()
    tag='lowc' if name=='low_contrast' else ('slow' if name=='approach' else 'red')
    for k in range(120):
        t=k/15; x=T.SCENARIOS[name](t); d.mocap_pos[1]=x; mujoco.mj_forward(m,d)
        rgb=h.rgb().astype(float)+rng.normal(0,3,(360,640,3)); g=cv2.cvtColor(np.clip(rgb,0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY); R=h.R()
        rel=T.rotvec_matrix(rng.normal(0,T.GYRO_NOISE/np.sqrt(15),3))@(S@R.T@Rp@S)
        tv=S@R.T@(Cp-d.cam_xpos[h.cam])+rng.normal(0,T.JOINT_POSITION_NOISE/2,3); n=S@Rp.T@np.array([0,0,-1.]); H0=float(Cp[2]); Rp=R; Cp=d.cam_xpos[h.cam].copy()
        t0=time.perf_counter(); bg.update(g,rel,tv,n,H0); ms.append((time.perf_counter()-t0)*1000)
        h.target=h.home+np.array([.1*np.sin(.9*t),.3*np.sin(.6*t)])
        if bg.ready and k%3==0:
            D=bg.difference()
            for key,pt in (('object',x),('mirror',x*[1,1,-1])):
                u,v,vis=h.project(pt)
                if not vis or not 30<u<610 or not 30<v<330: continue
                dist=np.linalg.norm(pt-d.cam_xpos[h.cam]); r=max(8,0.03*h.K[0,0]/dist)
                c=bg.continuity(u,v,r)
                xx,yy=int(u/2),int(v/2); rr=max(2,int(r/2)); dd=float(D[max(0,yy-rr):yy+rr,max(0,xx-rr):xx+rr].mean())
                add(f'{tag}/{key}',c,dd)
        for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
print('update ms median %.1f'%np.median(ms))
for k,v in sorted(res.items()):
    a=np.array(v); c=a[:,0]; ok=~np.isnan(c)
    print(k.ljust(14),'n',len(a),'judged %.0f%%'%(100*ok.mean()),'cont med %.2f p10 %.2f p90 %.2f >0.5: %.0f%%'%(np.median(c[ok]),np.percentile(c[ok],10),np.percentile(c[ok],90),100*(c[ok]>.5).mean()) if ok.any() else '','| diff med %.1f'%np.median(a[:,1]))
