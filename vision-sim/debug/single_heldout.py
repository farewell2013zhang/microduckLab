import sys,time; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,torch
import heldout as H, track_sim as T
from train_concepts import ConceptNet
torch.set_num_threads(4)
for path in sys.argv[1:]:
    c=torch.load(path,weights_only=False,map_location='cpu'); net=ConceptNet(width=c['width']); net.load_state_dict(c['state']); net.eval(); rows=[]; ms=[]
    print(path,'params',sum(p.numel() for p in net.parameters()),c['row'].get('epoch'))
    for name,(p,edit,kind,rgba,size,change) in H.WORLDS.items():
        m=T.build_model(rgba,edit); geom=H.set_target(m,kind,rgba,size); rng=np.random.default_rng(401)
        d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
        seg=mujoco.Renderer(m,height=T.HEIGHT,width=T.WIDTH); seg.enable_segmentation_rendering()
        floor=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'floor'); tg=[];ob=[];fl=[]; seen=0;hit=0
        for k in range(0,90,5):
            t=k/15; d.mocap_pos[1]=T.SCENARIOS[p](t); mujoco.mj_forward(m,d)
            rgb=h.rgb().astype(np.float32); rgb=np.clip(rgb+rng.normal(0,3,rgb.shape),0,255).astype(np.uint8)
            seg.update_scene(d,camera=h.cam); s=seg.render(); g=s[...,0]*(s[...,1]==mujoco.mjtObj.mjOBJ_GEOM)-(s[...,1]!=mujoco.mjtObj.mjOBJ_GEOM)
            target=g==geom; things=(g>=0)&(g!=floor); ff=g==floor
            x=cv2.resize(rgb,(160,90),interpolation=cv2.INTER_AREA); t0=time.perf_counter()
            with torch.no_grad(): sf,_=net(torch.from_numpy(x).permute(2,0,1)[None].float()/255)
            ms.append((time.perf_counter()-t0)*1000); pick=sf.argmax(1)[0].numpy()
            small=lambda a:cv2.resize(a.astype(np.uint8),(160,90),interpolation=cv2.INTER_NEAREST)>0
            tt,oo,fo=small(target),small(things),small(ff); q=pick==1
            ob.append((q&oo).sum()/max(1,(q|oo).sum())); fl.append(((pick==2)&fo).sum()/max(1,((pick==2)|fo).sum()))
            if tt.sum()>=6: seen+=1; tg.append((q&tt).sum()/tt.sum()); hit+=(q&tt).any()
            h.target=h.home+np.array([.1*np.sin(.6*t),.3*np.sin(.4*t)])
            for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
        seg.close(); h.renderer.close()
        rows.append((np.mean(ob),np.mean(fl),np.mean(tg) if tg else np.nan,hit/max(1,seen)))
        print(' ',name.ljust(22),'objects IoU %.2f floor IoU %.2f target covered %.0f%% found %.0f%% (n=%d)'%(rows[-1][0],rows[-1][1],100*rows[-1][2],100*rows[-1][3],seen),flush=True)
    a=np.array(rows); print('  MEAN objects %.2f floor %.2f target covered %.0f%% found %.0f%% ms %.1f'%(np.nanmean(a[:,0]),np.nanmean(a[:,1]),100*np.nanmean(a[:,2]),100*np.nanmean(a[:,3]),np.median(ms)))
