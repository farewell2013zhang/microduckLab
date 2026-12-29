import sys; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,track_sim as T
m=T.build_model(T.RED); S=np.diag([1.,-1,-1])
def hp(a): return cv2.GaussianBlur(a,(3,3),0).astype(np.float32)-cv2.GaussianBlur(a,(15,15),0).astype(np.float32)
def ncc(a,b,mask):
    a,b=a[mask],b[mask]; a=a-a.mean(); b=b-b.mean(); return float((a*b).sum()/max(1e-6,np.sqrt((a*a).sum()*(b*b).sum())))
res={'object':[],'mirror':[],'floor':[]}
for name,seed,back in [(n,s,4) for n in ('circle','fast','rolling','crossing') for s in (0,1)]:
    rng=np.random.default_rng(seed); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
    frames=[];Rs=[]
    for k in range(120):
        t=k/15; x=T.SCENARIOS[name](t); d.mocap_pos[1]=x; mujoco.mj_forward(m,d)
        rgb=h.rgb().astype(float)+rng.normal(0,3,(360,640,3)); g=cv2.cvtColor(np.clip(rgb,0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY); R=h.R(); frames.append(g); Rs.append(R)
        h.target=h.home+np.array([.1*np.sin(.9*t),.3*np.sin(.6*t)])
        if k>=back and k%3==0:
            rel=S@R.T@Rs[k-back]@S; H=h.K@rel@np.linalg.inv(h.K); old=cv2.warpPerspective(frames[k-back],H,(640,360))
            for key,pt in (('object',x),('mirror',x*[1,1,-1]),('floor',x*[1,1,0]+[0.12,0.1,0])):
                u,v,vis=h.project(pt)
                if not vis or not 25<u<615 or not 25<v<335: continue
                r=int(np.clip(0.03*h.K[0,0]/max(.2,np.linalg.norm(pt-d.cam_xpos[h.cam])),6,24)); mask=np.zeros((360,640),bool); cv2.circle(mm:=np.zeros((360,640),np.uint8),(int(u),int(v)),r,1,-1); mask=mm>0
                res[key].append(ncc(hp(g),hp(old),mask))
        for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
for k,v in res.items():
    v=np.array(v); print(k.ljust(7),'n',len(v),'median %.2f p10 %.2f p90 %.2f'%(np.median(v),np.percentile(v,10),np.percentile(v,90)),' frac>0.5: %.2f'%(v>.5).mean())
