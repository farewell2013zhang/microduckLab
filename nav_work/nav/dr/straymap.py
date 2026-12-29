"""straymap.py OUT.png MC.jsonl...: truth pose per frame; all ToF hits accumulated in 2 cm cells, whole house.
Grey = truth obstacles; hit density (log) in colour: hits > 7.5 cm from true obstacles red, others green."""
import json, sys, math, numpy as np, cv2
sys.path.insert(0,'/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav/wt')
import truemap
occ,dt,tx0,ty0,tr=truemap.occ,truemap.dt,truemap.tx0,truemap.ty0,truemap.tr
H=np.zeros(occ.shape)
for f in sys.argv[2:]:
    for l in open(f):
        if not l.startswith('{"d_odom'): continue
        d=json.loads(l); m=d.get('mcl')
        if not m: continue
        x,y,th=d['truth']; c,s=math.cos(th),math.sin(th)
        for p in m['zh']:
            i=int((x+c*p[0]-s*p[1]-tx0)/tr); j=int((y+s*p[0]+c*p[1]-ty0)/tr)
            if 0<=j<H.shape[0] and 0<=i<H.shape[1]: H[j,i]+=1
img=np.full(occ.shape+(3,),255,np.uint8); img[occ>0]=(150,150,150)
v=np.clip(np.log1p(H)/np.log1p(np.percentile(H[H>0],99)),0,1)
far=(dt>0.075)&(occ==0)
img[(H>0)&far]=np.stack([255*(1-v),255*(1-v),255*np.ones_like(v)],-1)[(H>0)&far].astype(np.uint8)
img[(H>0)&~far]=np.stack([255*(1-v),180+0*v,255*(1-v)],-1)[(H>0)&~far].astype(np.uint8)
img=img[::-1]; print(tr, occ.shape, 'stray share', H[far].sum()/H.sum())
cv2.imwrite(sys.argv[1],img)
