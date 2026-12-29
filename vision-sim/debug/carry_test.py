import sys,time; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,heldout as H,track_sim as T
from carried_mask import CarriedMask
S=np.diag([1.,-1,-1])
WORLDS=[('wood_circle',300),('carpet_rolling',300),('tile_approach',300),('walker_on_wood',301)]
if len(sys.argv)>1: WORLDS=[(n,int(sys.argv[1])) for n in H.WORLDS if len(sys.argv)<3 or n==sys.argv[2]]
DUMP=len(sys.argv)>2
for name,seed in WORLDS:
    p,edit,kind,rgba,size,change=H.WORLDS[name]
    m=T.build_model(rgba,edit); geom=H.set_target(m,kind,rgba,size); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
    seg=mujoco.Renderer(m,height=360,width=640); seg.enable_segmentation_rendering(); rng=np.random.default_rng(seed)
    on=H.pulsing_light if change is True else H.walking_shape(geom) if change=='walk' else None
    w=cv2.VideoWriter(f'samples/carried/{name}_s{seed}.mp4',cv2.VideoWriter_fourcc(*'avc1'),15,(360,640))
    Rp=None;cm=None;rows=[];ms=[]
    for k in range(180):
        t=k/15; d.mocap_pos[1]=T.SCENARIOS[p](t)
        if on: on(m,t)
        mujoco.mj_forward(m,d)
        rgb=np.clip(h.rgb().astype(np.float32)+rng.normal(0,3,(360,640,3)),0,255).astype(np.uint8)
        seg.update_scene(d,camera=h.cam); s=seg.render(); truth=(s[...,0]==geom)&(s[...,1]==mujoco.mjtObj.mjOBJ_GEOM)
        R=h.R(); rel=np.eye(3) if Rp is None else S@R.T@Rp@S; Rp=R; HH=h.K@rel@np.linalg.inv(h.K)
        if cm is None and truth.sum()>300: cm=CarriedMask(truth,rgb); mask=truth.copy()
        elif cm is not None:
            t0=time.perf_counter(); mask=cm.update(rgb,HH); ms.append((time.perf_counter()-t0)*1000)
        else: mask=np.zeros(truth.shape,bool)
        if cm is not None: rows.append((k,int(truth.sum()),int(mask.sum()),(mask&truth).sum()/max(1,(mask|truth).sum()),cm.note))
        o=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); o[mask]=(0.5*o[mask]+0.5*np.array([0,255,0])).astype(np.uint8)
        c,_=cv2.findContours(truth.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,c,-1,(255,255,255),1)
        o=cv2.rotate(o,cv2.ROTATE_90_CLOCKWISE); cv2.putText(o,f't={t:.1f} area {int(mask.sum())} truth {int(truth.sum())}',(6,18),0,.45,(255,255,255),1); w.write(o)
        if DUMP and cm is not None and truth.sum()>100 and rows[-1][3]<.5: cv2.imwrite(f'debug/bad/{name}_{k:03d}.png',o)
        h.target=h.home+np.array([.08*np.sin(.7*t),.25*np.sin(.5*t)])
        for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
    if DUMP:
        for r in rows: print(*r[:3],'%.2f'%r[3],r[4])
    w.release(); seg.close(); h.renderer.close()
    vis=[r for r in rows if r[1]>100]; a=np.array([r[3] for r in vis]); held=sum('kept' in r[4] for r in rows)
    false=sum(1 for r in rows if r[1]<=100 and r[2]>0)  # a mask where the object is not to be seen
    print(name.ljust(22),seed,'IoU %.2f under0.5 %3d false %3d ms %.0f'%(a.mean(),(a<.5).sum(),false,np.median(ms)),flush=True)
