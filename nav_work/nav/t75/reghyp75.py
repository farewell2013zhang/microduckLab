"""t75/reghyp75.py OUTDIR: region-hypothesis images (original+truth | tex69 atoms | T75 big hypotheses | stationarity G) for s9100 g41, s310 cardboard g163, camo_wood s304 g67."""
import sys, time; N='/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0,f'{N}/t66'); sys.path.insert(0,f'{N}/t69'); sys.path.insert(0,f'{N}/t59'); sys.path.insert(0,f'{N}/t75')
import common61b as C, tex69 as TX, reg75 as RG, numpy as np, cv2
import truth59 as TR, lk51 as LK
for kv in []:
    pass
od=sys.argv[1]; import os; os.makedirs(od, exist_ok=True)
for st,tag,g in [('sim','vs59phg_s9100',41),('sim','vs59rea_boxes_tile_cardboard_s310',163),('sim','vs59hld_camo_wood_s304',67)]:
    cl=C.clip_of(st,tag); pal=TX.palette(cl); im=cv2.resize(cl.img(g),(C.W//2,C.H//2),interpolation=cv2.INTER_AREA)
    t=time.time(); R=RG.hyp(im,pal); dt=time.time()-t
    try: tm=LK.truth_half(TR.seg(tag),cl.Z,g,C.R4)
    except Exception as e: tm=None; print("truth fail",e)
    if tm is not None and tm.shape[0]!=C.H//2: tm=cv2.resize(tm.astype(np.uint8),(C.W//2,C.H//2),interpolation=cv2.INTER_NEAREST)>0
    rng=np.random.RandomState(1); S4=4
    def colr(l,n):
        c=rng.randint(40,255,(n,3)).astype(np.uint8); v=c[l]; v=cv2.resize(v,(C.W*2,C.H*2),interpolation=cv2.INTER_NEAREST)
        e=cv2.resize((cv2.Laplacian(l.astype(np.float32),cv2.CV_32F)!=0).astype(np.uint8),(C.W*2,C.H*2),interpolation=cv2.INTER_NEAREST)>0; v[e]=255; return v
    a=cv2.resize(cl.img(g),(C.W*2,C.H*2),interpolation=cv2.INTER_NEAREST)
    if tm is not None:
        cs,_=cv2.findContours(cv2.resize(tm.astype(np.uint8),(C.W*2,C.H*2),interpolation=cv2.INTER_NEAREST),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(a,cs,-1,(0,255,0),1)
    b=colr(R['atoms']['lab'],R['atoms']['n']); c=colr(R['hyp'],R['nh'])
    gm=cv2.resize((np.clip(R['G']/0.6,0,1)*255).astype(np.uint8),(C.W*2,C.H*2)); gm=cv2.cvtColor(gm,cv2.COLOR_GRAY2BGR)
    if tm is not None:
        hs=R['hyp'][tm]; u,cn=np.unique(hs,return_counts=True); tin=[(int(x),int(y),int((R['hyp']==x).sum())) for x,y in zip(u,cn) if y>=10]
    else: tin=[]
    hdr=np.zeros((36,a.shape[1]*2,3),np.uint8)
    cv2.putText(hdr,f"{tag} g{g} | original+truth(green) | tex69 atoms ({R['atoms']['n']}) | T75 big hypotheses ({R['nh']}) | stationarity G of the large-scale texture field (bright=window crosses an outline)",(4,14),0,0.38,(255,255,255),1)
    cv2.putText(hdr,f"truth covered by hyps (id,px in truth,hyp px): {tin[:6]} info {R['info']} {dt*1000:.0f} ms",(4,30),0,0.36,(255,255,255),1)
    cv2.imwrite(f'{od}/{tag}_g{g}.jpg',np.vstack([hdr,np.vstack([np.hstack([a,b]),np.hstack([c,gm])])]))
    print(tag,g,R['info'],f'{dt*1000:.0f}ms',tin[:8])
