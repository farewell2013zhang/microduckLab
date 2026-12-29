"""diag/m3/drawb.py TAG OUT F...: original | con px (cyan) + S1 regions (yellow) | bodies (magenta=strict, red=not strict) ; truth green, 3x zoom crop"""
import sys, pickle, glob, zlib
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; D=f'{N}/t62'
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', f'{N}/t59', D): sys.path.insert(0, p)
import numpy as np, cv2
import ref46 as M, render44 as R4, lk51 as LK, common61b as CB, truth59 as TR
TR.patch(M)
tag, out = sys.argv[1], sys.argv[2]; FS=[int(x) for x in sys.argv[3:]]
CB.setroot('sim', tag); M.N=f'{N}/t59/root'; clip=M.Clip(tag); S=TR.seg(tag); Z=clip.Z
A=pickle.load(open(glob.glob(f'{D}/out/sets/m3_sim/*/dump_{tag}_*.pkl')[0],'rb'))['dump']
def uz(b): return np.unpackbits(np.frombuffer(zlib.decompress(b), np.uint8))[:M.H*M.W].reshape(M.H,M.W).astype(bool)
rows=[]
for f in FS:
    img=clip.img(f); tm=LK.truth_half(S,Z,f,R4); d=A[f]
    ys,xs=np.nonzero(tm); cx,cy=int(xs.mean()),int(ys.mean()); r=40
    x0,y0=max(cx-r,0),max(cy-r,0); x1,y1=min(cx+r,M.W),min(cy+r,M.H)
    def ol(im,m,c):
        cs,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(im,cs,-1,c,1)
    a=img.copy(); ol(a,tm,(0,255,0))
    b=img.copy()
    if 'con' in d: b[uz(d['con'])]=(255,255,0)
    for m in d.get('s1',[]): ol(b,uz(m),(0,255,255))
    ol(b,tm,(0,255,0))
    c=img.copy()
    for bd in d['bodies']:
        m=uz(bd['body'])
        if (m&tm).sum()<10: continue
        c[m]=(c[m]*0.4+np.array((255,0,255) if bd['strict'] else (0,0,255))*0.6).astype(np.uint8)
    ol(c,tm,(0,255,0))
    pan=[cv2.resize(x[y0:y1,x0:x1],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST) for x in (a,b,c)]
    row=np.hstack(pan); hdr=np.zeros((22,row.shape[1],3),np.uint8)
    cv2.putText(hdr,f'{tag} f{f}: original | con px cyan, S1 regions yellow | bodies (red=not strict, magenta=strict); truth green',(4,15),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,255,255),1)
    rows.append(np.vstack([hdr,row]))
w=max(r.shape[1] for r in rows); rows=[np.pad(r,((0,0),(0,w-r.shape[1]),(0,0))) for r in rows]
cv2.imwrite(out,np.vstack(rows)); print(out)
