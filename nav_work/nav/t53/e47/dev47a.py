"""dev47a: per clip frame: t46 seeds -> filled body -> verify; prints summary, details to dev/a_rows.pkl"""
import sys, os, pickle, time
sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e47'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2, ref46 as M, ref47 as Q, render44 as R4
tag='t42v_l_s218'; clip=M.Clip(tag); T=clip.T; Z=clip.Z
S=dict(np.load(f'{M.N}/t53/seg/{tag}.seg44.npz'))
fr=[f for f in list(range(2600,2701))+list(range(7266,7367)) if (170-0.01<=T[f]<=174.01) or (450-0.01<=T[f]<=454.51)]
if len(sys.argv)>1: fr=[f for f in fr if int(sys.argv[1])<=f<=int(sys.argv[2])]
rows={}
for f in fr:
    t0=time.time(); F=Q.get_F(clip,f,'dev/Fc')
    lab,edge=Q.zones(F)
    tm=R4.mask_of(S,f) if Z['npx'][f]>0 else np.zeros((640,360),bool)
    tmh=cv2.resize(tm.astype(np.uint8),(M.W,M.H),interpolation=cv2.INTER_NEAREST)>0
    out=[]
    for kind in ('regs','cand'):
        for g in F[kind]:
            body,info=Q.fill_body(F,lab,edge,g['mask'],g['fit'])
            if body is None: out.append(dict(kind=kind,body=None)); continue
            ok,bf,ws,ex=Q.verify(F,body)
            out.append(dict(kind=kind,body=np.packbits(body),iou=Q.iou(body,tmh),area=int(body.sum()),ok=ok,
                 z=bf['z'] if bf else 0,g=bf['g'] if bf else 0,grel=bf['grel'] if bf else 0,agree=bf['agree'] if bf else 0,
                 strict=ex['strict'],tj=(round(ex['traj']['r2'],2),round(ex['traj']['cos'],2),round(ex['traj']['ratio'],2),round(ex['traj']['g'],1)) if ex['traj'] else None,vw=ex['vote']['w'],va=ex['vote']['a'],wins=[(round(w['z'],1),round(w['grel'],1),w['ok']) for w in ws],seedin=float((g['mask']&tmh).sum()/max(g['mask'].sum(),1))))
    rows[f]=out
    s=' '.join(f"{o['kind'][0]}:{'OK' if o.get('ok') else '--'} iou{o.get('iou',0):.2f} a{o.get('area',0)} z{o.get('z',0):.1f} g{o.get('g',0):.1f} gr{o.get('grel',0):.1f} ag{o.get('agree',0):.2f} {'STRICT' if o.get('strict') else ''} v{o.get('vw')}/{o.get('va')} {''.join('+' if w[2] else '.' for w in o.get('wins',[]))}" for o in out if o['body'] is not None)
    print(f, f"{T[f]:.2f} sp{Z['tspeed'][f]:.2f} npx{Z['npx'][f]} ms{(time.time()-t0)*1000:.0f}", s, flush=True)
pickle.dump(rows,open('dev/a_rows.pkl','wb'))
