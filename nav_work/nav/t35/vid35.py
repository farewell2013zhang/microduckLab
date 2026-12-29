"""t35/vid35.py: H.264 clips of c3m3 failures on twin tuning recs. Left = original, right = result:
green = truth target, magenta = net moving mask (Be7f), red box/dot = lock (c3m3), yellow ring = memory/hold output.
Kinds: never = target visible & moving but no lock; wrong = locked on something else while target visible; stoplost = target stopped <3s, lock lost."""
import sys, os, json, glob, subprocess, numpy as np, cv2
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t7','g7','t19/truth'): sys.path.insert(0,f'{N}/{p}')
from load import load
from truth19 import truth_v19
TAGS=[f'{a}_l_s{s}' for a in ('t9b','t9f1','t9f2','t9f12') for s in (37,39,42)]
def runs(x):
    R=[];i=0
    while i<len(x):
        if x[i]:
            j=i
            while j<len(x) and x[j]: j+=1
            R.append((i,j)); i=j
        else: i+=1
    return R
C={'never':[],'wrong':[],'stoplost':[]}
for tag in TAGS:
    f=np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v19.npz'); vis,on,trk=f['vis'].astype(bool),f['on'].astype(bool),f['trk'].astype(bool); n=len(vis)
    sp=np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:n]; st=sp<=0.1; sc=np.zeros(n); c=0
    for i in range(n): c=c+1 if st[i] else 0; sc[i]=c
    X={'never':vis&~st&~trk,'wrong':vis&trk&~on,'stoplost':vis&st&(sc<45)&~on}
    for k,x in X.items():
        for a,b in runs(x):
            if b-a>=20: C[k].append((b-a,tag,a,b))
pick=[]
for k in C:
    used=set()
    for L,tag,a,b in sorted(C[k],reverse=True):
        if tag[:-4] in used: continue
        used.add(tag[:-4]); pick.append((k,L,tag,a,b))
        if len([p for p in pick if p[0]==k])==2: break
def netidx(tag):
    D={}
    for fp in sorted(glob.glob(f'{N}/t19/cache_real/{tag}.c*.npz')):
        z=np.load(fp)
        for key in z.files:
            if key.startswith('i_'): D[int(z[key])]=(fp,key[2:])
    return D
out=[]; od=f'{N}/t35/vid'
for k,L,tag,a,b in pick:
    G=load(tag,f'{N}/t9/runs')['F']; rows=[json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_c3c.jsonl')]
    Z={kk:v for kk,v in np.load(f'{N}/t19/truth/{tag}.truth19.npz').items()}; D=netidx(tag); zc={}
    s,e=max(0,a-30),min(len(rows),b+30); fr=f'{od}/tmp'; os.makedirs(fr,exist_ok=True)
    for fn in glob.glob(f'{fr}/*.png'): os.remove(fn)
    lastm=None
    for j,i in enumerate(range(s,e)):
        bgr=cv2.imread(G['path'][i]); res=bgr.copy(); h,w=bgr.shape[:2]
        ni=i if i in D else (i-1 if i-1 in D else None)
        if ni is not None:
            fp,kk=D[ni]
            if fp not in zc: zc.clear(); zc[fp]=np.load(fp)
            m=np.unpackbits(zc[fp]['mask_'+kk])[:h*w].reshape(h,w).astype(bool); lastm=m
        if lastm is not None: res[lastm]=(0.5*res[lastm]+[127,0,127]).astype(np.uint8)
        tm=truth_v19(bgr,Z,i)[0]; cnts,_=cv2.findContours(tm.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(res,cnts,-1,(0,255,0),2)
        r=rows[i]
        if r['st']=='track' and r.get('u') is not None:
            if r.get('bb'): cv2.rectangle(res,tuple(r['bb'][:2]),tuple(r['bb'][2:]),(0,0,255),2)
            cv2.circle(res,(int(r['u']),int(r['v'])),6,(0,0,255),-1)
        elif r.get('u') is not None: cv2.circle(res,(int(r['u']),int(r['v'])),10,(0,255,255),2)
        inside=a<=i<b
        lab={'never':'NO LOCK','wrong':'WRONG LOCK','stoplost':'STOPPED, LOST'}[k] if inside else ''
        cv2.putText(res,f"{tag} f{i} {r['st']} spd {Z['speed'][i]:.2f} m/s",(6,20),0,0.55,(255,255,255),2)
        if lab: cv2.putText(res,lab,(6,h-12),0,0.9,(0,0,255),2)
        cv2.imwrite(f'{fr}/{j:05d}.png',np.hstack([bgr,res]))
    p=f'{od}/{k}_{tag}_f{a}_n{L}.mp4'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate','15','-i',f'{fr}/%05d.png','-c:v','libx264','-pix_fmt','yuv420p','-crf','23',p],check=True)
    out.append(p); print(k,L,tag,a,b,p,flush=True)
