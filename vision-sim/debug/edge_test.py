import sys; sys.path.insert(0,'.')
import numpy as np,cv2,mujoco,heldout as H,track_sim as T
from edge_regions import closed_regions,moving_regions
from scene_tracker import SurfaceNet
net=SurfaceNet()
name='pulsing_light_wood'; p,edit,kind,rgba,size,change=H.WORLDS[name]
m=T.build_model(rgba,edit); geom=H.set_target(m,kind,rgba,size); d=mujoco.MjData(m); d.qpos[:]=m.key('STAND').qpos; mujoco.mj_forward(m,d); h=T.Head(m,d); mujoco.mj_forward(m,d)
seg=mujoco.Renderer(m,height=360,width=640); seg.enable_segmentation_rendering(); rng=np.random.default_rng(301); S=np.diag([1.,-1,-1])
Rp=None; prev=None; ims=[]; score=[]
for k in range(150):
    t=k/15; d.mocap_pos[1]=T.SCENARIOS[p](t); H.pulsing_light(m,t); mujoco.mj_forward(m,d)
    rgb=np.clip(h.rgb().astype(np.float32)+rng.normal(0,3,(360,640,3)),0,255).astype(np.uint8)
    seg.update_scene(d,camera=h.cam); s=seg.render(); truth=(s[...,0]==geom)&(s[...,1]==mujoco.mjtObj.mjOBJ_GEOM)
    R=h.R(); rel=np.eye(3) if Rp is None else S@R.T@Rp@S; Rp=R; HH=h.K@rel@np.linalg.inv(h.K)
    pats=closed_regions(rgb)
    if prev is not None:
        res=moving_regions(prev,pats,HH,rgb,net.objects(rgb),prev_rgb)
        mask=np.zeros((360,640),bool)
        for r in res:
            n=r['new']; x,y,w,hh=n.box; mask[y:y+hh,x:x+w]|=n.mask
        if truth.sum()>200:
            inter=(mask&truth).sum(); score.append((t,int(truth.sum()),int(mask.sum()),round(inter/max(1,truth.sum()),2),round(inter/max(1,mask.sum()),2),len(res)))
        if False:
            import edge_regions as E
            print('frame',k,'regions now',[(round(q.u),round(q.v),int(q.area)) for q in pats])
            print('prev',[(round(q.u),round(q.v),int(q.area)) for q in prev])
            from tracker import apply_h
            print('H shift at centre',[round(v,1) for v in apply_h(HH,320,180)])
            for n in pats:
                b=None
                for o in prev:
                    u,v=cv2.perspectiveTransform(np.float32([[[o.u,o.v]]]),HH)[0,0]; fl=(n.u-u,n.v-v); sc=E.pair_score(n,o)
                    if b is None or sc['all']>b[0]['all']: b=(sc,fl,o)
                if b: print(' region',int(n.area),'to',int(b[2].area),'flow',np.round(b[1],1),{k_:round(v_,2) for k_,v_ in b[0].items()})
        if k in (21,40,73,79,86,110):
            o=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); o[mask]=(0.4*o[mask]+0.6*np.array([0,255,0])).astype(np.uint8)
            c,_=cv2.findContours(truth.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,c,-1,(255,255,255),1)
            o=cv2.rotate(o,cv2.ROTATE_90_CLOCKWISE); cv2.putText(o,f't={t:.1f} regions={len(pats)} moving={len(res)}',(6,20),0,.5,(255,255,255),1); ims.append(cv2.resize(o,(216,384)))
    prev=pats; prev_rgb=rgb
    h.target=h.home+np.array([.08*np.sin(.7*t),.25*np.sin(.5*t)])
    for _ in range(3): h.servo_tick(); mujoco.mj_kinematics(m,d)
a=np.array([x[1:] for x in score]); print('frames with target',len(a),'mean covered %.2f mean precision %.2f, frames with some cover %.0f%%, mean regions flagged %.1f'%(a[:,2].mean(),a[:,3].mean(),100*(a[:,2]>.5).mean(),a[:,4].mean()))
print(score[::15])
cv2.imwrite('debug/edge_test.png',cv2.hconcat(ims))
