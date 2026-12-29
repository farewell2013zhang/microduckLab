import sys; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,torch
import heldout as H, track_sim as T, gen_data as G
from train_concepts import ConceptNet
path=sys.argv[1] if len(sys.argv)>1 else 'models/concepts_v1/best.pt'
c=torch.load(path,weights_only=False,map_location='cpu'); net=ConceptNet(width=c['width']); net.load_state_dict(c['state']); net.eval(); torch.set_num_threads(4)
S=np.diag([1.,-1,-1]); all_=[]
for name,(p,edit,kind,rgba,size,change) in H.WORLDS.items():
    if name.startswith('stop'): continue
    m=T.build_model(rgba,edit); geom=H.set_target(m,kind,rgba,size); rng=np.random.default_rng(400)
    d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
    seg=mujoco.Renderer(m,height=T.HEIGHT,width=T.WIDTH); seg.enable_segmentation_rendering()
    on=H.pulsing_light if change is True else H.walking_shape(geom) if change=='walk' else None
    fr,rel=[],[]; Rp=None; ious=[];hit=n=fa=e=0; floor=[]; ms=[]
    import time
    for phase,N in (('move',90),('still',30)):
      for k in range(N):
        t=k/15; d.mocap_pos[1]=T.SCENARIOS[p](t) if phase=='move' else (6,0,.2)
        if on: on(m,t)
        mujoco.mj_forward(m,d); rgb=h.rgb().astype(np.float32); rgb=np.clip(rgb+rng.normal(0,3,rgb.shape),0,255).astype(np.uint8)
        seg.update_scene(d,camera=h.cam); s=seg.render(); y=(s[...,0]==geom)&(s[...,1]==mujoco.mjtObj.mjOBJ_GEOM)
        fl=(s[...,0]==mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'floor'))&(s[...,1]==mujoco.mjtObj.mjOBJ_GEOM)
        R=h.R(); r=np.eye(3) if Rp is None else T.rotvec_matrix(rng.normal(0,T.GYRO_NOISE/np.sqrt(15),3))@(S@R.T@Rp@S); Rp=R
        fr.append(rgb);rel.append(r)
        h.target=h.home+np.array([.1*np.sin(.9*t),.3*np.sin(.6*t)])
        for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
        if len(fr)>G.INPUT_FRAMES and k%3==0 and (phase=='move' or k>6):
            x=G.stack(fr,rel,len(fr)-1,h.K); t0=time.perf_counter()
            with torch.no_grad(): sf,_=net(torch.from_numpy(x).permute(2,0,1)[None].float()/255)
            ms.append((time.perf_counter()-t0)*1000); pick=sf.argmax(1)[0].numpy(); q=pick==1
            yy=cv2.resize(y.astype(np.uint8),(G.OUT_W,G.OUT_H),interpolation=cv2.INTER_NEAREST)>0
            ff=cv2.resize(fl.astype(np.uint8),(G.OUT_W,G.OUT_H),interpolation=cv2.INTER_NEAREST)>0
            floor.append(((pick==2)&ff).sum()/max(1,((pick==2)|ff).sum()))
            if yy.any(): n+=1; ious.append((q&yy).sum()/max(1,(q|yy).sum())); hit+=(q&yy).any()
            elif phase=='still': e+=1; fa+=q.sum()>=6
    seg.close(); h.renderer.close()
    all_.append((np.mean(ious),hit/max(1,n),fa/max(1,e) if e else np.nan,np.mean(floor)))
    print(name.ljust(22),'moving IoU %.2f found %3.0f%% (n=%d) false alarm %3.0f%% (n=%d) floor IoU %.2f ms %.0f'%(np.mean(ious),100*hit/max(1,n),n,100*fa/max(1,e),e,np.mean(floor),np.median(ms)),flush=True)
a=np.array(all_); print('mean IoU %.2f found %.0f%% false alarm %.0f%% floor %.2f'%(a[:,0].mean(),100*a[:,1].mean(),100*np.nanmean(a[:,2]),a[:,3].mean()))
