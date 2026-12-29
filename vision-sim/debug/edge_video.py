import sys; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,heldout as H,track_sim as T
from edge_regions import closed_regions,moving_regions
from scene_tracker import SurfaceNet
net=SurfaceNet(); S=np.diag([1.,-1,-1])
for name,seed in (('pulsing_light_wood',301),('walker_on_tile',300),('wood_fast',300),('carpet_rolling',300),('plain_crossing',301),('tile_approach',300)):
    p,edit,kind,rgba,size,change=H.WORLDS[name]
    m=T.build_model(rgba,edit); geom=H.set_target(m,kind,rgba,size); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
    seg=mujoco.Renderer(m,height=360,width=640); seg.enable_segmentation_rendering(); rng=np.random.default_rng(seed)
    on=H.pulsing_light if change is True else H.walking_shape(geom) if change=='walk' else None
    w=cv2.VideoWriter(f'samples/edge_detector/{name}_s{seed}.mp4',cv2.VideoWriter_fourcc(*'avc1'),15,(360,640))
    Rp=None;prev=None;prev_rgb=None;st=[];notobj=[]
    for k in range(180):
        t=k/15; d.mocap_pos[1]=T.SCENARIOS[p](t)
        if on: on(m,t)
        mujoco.mj_forward(m,d)
        rgb=np.clip(h.rgb().astype(np.float32)+rng.normal(0,3,(360,640,3)),0,255).astype(np.uint8)
        seg.update_scene(d,camera=h.cam); s=seg.render(); truth=(s[...,0]==geom)&(s[...,1]==mujoco.mjtObj.mjOBJ_GEOM)
        R=h.R(); rel=np.eye(3) if Rp is None else S@R.T@Rp@S; Rp=R; HH=h.K@rel@np.linalg.inv(h.K)
        pats=closed_regions(rgb); mask=np.zeros((360,640),bool); n=0
        if prev is not None:
            for r in moving_regions(prev,pats,HH,rgb,net.objects(rgb),prev_rgb):
                q=r['new']; x,y,ww,hh=q.box; mask[y:y+hh,x:x+ww]|=q.mask; n+=1
        if truth.sum()>150:
            i=(mask&truth).sum(); st.append((i/truth.sum(), i/mask.sum() if mask.sum() else np.nan))
        if mask.sum(): notobj.append((mask&~truth).sum())
        o=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); o[mask]=(0.5*o[mask]+0.5*np.array([0,255,0])).astype(np.uint8)
        c,_=cv2.findContours(truth.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,c,-1,(255,255,255),1)
        o=cv2.rotate(o,cv2.ROTATE_90_CLOCKWISE); cv2.putText(o,f't={t:.1f} regions={n}  white=truth green=found',(6,18),0,.42,(255,255,255),1); w.write(o)
        prev=pats;prev_rgb=rgb
        h.target=h.home+np.array([.08*np.sin(.7*t),.25*np.sin(.5*t)])
        for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
    w.release(); seg.close(); h.renderer.close()
    a=np.array(st,float); print(name,seed,'frames with target',len(a),'found>50%% %.0f%%'%(100*(a[:,0]>.5).mean()),'clean(>70%% object) %.0f%% of frames with output'%(100*np.nanmean(a[:,1]>.7)),'max non-object px',max(notobj) if notobj else 0,flush=True)
