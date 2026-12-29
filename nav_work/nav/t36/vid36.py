"""t36/vid36.py: c3m3 failure clips under fk (runs from res/pick36.json, window run-3 s .. run+2 s), layout as t35/vid35b.py.
green = truth target, magenta = net moving mask, red box/dot = c3m3 lock; bottom bar = truth speed (green moving, grey still) + lock state."""
import sys, os, json, glob, subprocess, numpy as np, cv2
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t7','g7','t19/truth'): sys.path.insert(0,f'{N}/{p}')
from load import load
from truth19 import truth_v19
import json as _j
CASES=[(r["tag"],max(0,r["s"]-45),r["e"]+30,"fk") for r in json.load(open(f"{N}/t36/res/pick36.json")) if r["tag"] in sys.argv[1].split(",")]
def netidx(tag):
    D={}
    for fp in sorted(glob.glob(f'{N}/t19/cache_real/{tag}.c*.npz')):
        z=np.load(fp)
        for key in z.files:
            if key.startswith('i_'): D[int(z[key])]=(fp,key[2:])
    return D
od=f'{N}/t36/vid'; fr=f'{od}/tmp'; os.makedirs(fr,exist_ok=True)
for tag,s,e,k in CASES:
    G=load(tag,f'{N}/t9/runs')['F']; rows=[json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_c3c.jsonl')]
    sc=np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v19.npz'); vis,on=sc['vis'].astype(bool),sc['on'].astype(bool)
    Z={kk:v for kk,v in np.load(f'{N}/t19/truth/{tag}.truth19.npz').items()}; D=netidx(tag); zc={}; lastm=None
    for fn in glob.glob(f'{fr}/*.png'): os.remove(fn)
    for j,i in enumerate(range(s,e)):
        bgr=cv2.imread(G['path'][i]); res=bgr.copy(); h,w=bgr.shape[:2]
        ni=i if i in D else (i-1 if i-1 in D else None)
        if ni is not None:
            fp,kk=D[ni]
            if fp not in zc: zc.clear(); zc[fp]=np.load(fp)
            lastm=np.unpackbits(zc[fp]['mask_'+kk])[:h*w].reshape(h,w).astype(bool)
        if lastm is not None: res[lastm]=(0.5*res[lastm]+[127,0,127]).astype(np.uint8)
        tm=truth_v19(bgr,Z,i)[0]; cnts,_=cv2.findContours(tm.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(res,cnts,-1,(0,255,0),2)
        r=rows[i]
        if r['st']=='track' and r.get('u') is not None:
            if r.get('bb'): cv2.rectangle(res,tuple(r['bb'][:2]),tuple(r['bb'][2:]),(0,0,255),2)
            cv2.circle(res,(int(r['u']),int(r['v'])),6,(0,0,255),-1)
        sp=float(Z['speed'][i]); mov=sp>0.1
        lk='LOCK ON TARGET' if on[i] else ('LOCK ON WRONG THING' if r['st']=='track' else 'NO LOCK')
        tv='target VISIBLE' if vis[i] else 'target not visible'
        im=np.hstack([bgr,res]); bar=np.zeros((70,im.shape[1],3),np.uint8)
        cv2.putText(bar,f"{tag} f{i}  t={(i-s)/15:5.1f}s  target {'MOVING' if mov else 'still'} {sp:.2f} m/s  | {tv} | {lk}",(8,26),0,0.62,(255,255,255),2)
        for jj,ii in enumerate(range(s,e)):  # speed timeline
            x=int(8+(im.shape[1]-16)*jj/(e-s)); c=(0,200,0) if Z['speed'][ii]>0.1 else (90,90,90)
            cv2.line(bar,(x,40),(x,60),c,1)
            if on[ii]: cv2.line(bar,(x,62),(x,68),(0,0,255),1)
        x=int(8+(im.shape[1]-16)*j/(e-s)); cv2.line(bar,(x,36),(x,69),(255,255,255),2)
        cv2.imwrite(f'{fr}/{j:05d}.png',np.vstack([im,bar]))
    p=f'{od}/fk_{tag}_f{s}-{e}.mp4'; assert not os.path.exists(p), p
    subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate','15','-i',f'{fr}/%05d.png','-c:v','libx264','-pix_fmt','yuv420p','-crf','23',p],check=True)
    print(p, 'moving&visible frames', int((vis[s:e]&(Z['speed'][s:e]>0.1)).sum()), 'on', int(on[s:e].sum()), 'of', e-s, flush=True)
