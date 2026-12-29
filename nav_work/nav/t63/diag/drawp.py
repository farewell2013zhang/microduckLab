"""diag/drawp.py PKL OUT F...: original | T62 body (orig, red / magenta strict) | T63 body (bc / bcm / try), truth green; 3x crop"""
import sys, pickle
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; D=f'{N}/t63'
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', f'{N}/t59', D): sys.path.insert(0, p)
import numpy as np, cv2
import ref46 as M, render44 as R4, lk51 as LK, common61b as CB, truth59 as TR
TR.patch(M)
A=pickle.load(open(sys.argv[1],'rb')); tag=A['tag']; out=sys.argv[2]; FS=[int(x) for x in sys.argv[3:]]
CB.setroot('sim', tag); M.N=f'{N}/t59/root'; clip=M.Clip(tag); S=TR.seg(tag); Z=clip.Z
uz=lambda b: np.unpackbits(b)[:M.H*M.W].reshape(M.H,M.W).astype(bool)
def ol(im,m,c):
    cs,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(im,cs,-1,c,1)
def fill(im,m,c): im[m]=(im[m]*0.4+np.array(c)*0.6).astype(np.uint8)
rows=[]
for f in FS:
    img=clip.img(f); tm=LK.truth_half(S,Z,f,R4)
    ys,xs=np.nonzero(tm); cx,cy=int(xs.mean()),int(ys.mean()); r=36
    x0,y0=max(cx-r,0),max(cy-r,0); x1,y1=min(cx+r,M.W),min(cy+r,M.H)
    a=img.copy(); b=img.copy(); c=img.copy()
    for x in A['B'][f]:
        m=uz(x['body']); o=uz(x['orig']) if x['orig'] is not None else m
        if x['kind']=='bcm': fill(c,m,(255,0,255) if x['strict'] else (0,0,255)); continue
        if (o&tm).sum()>=10: fill(b,o,(255,0,255) if (x['strict'] and not x['bc']) else (0,0,255))
        if x['bc']: fill(c,m,(255,0,255))
        elif x.get('bctry') is not None and (uz(x['bctry'])&tm).sum()>=10: fill(c,uz(x['bctry']),(0,0,255))
    for oi,m in A['frames'][f]: ol(c,uz(m),(255,255,0))
    for im in (a,b,c): ol(im,tm,(0,255,0))
    pan=[cv2.resize(x[y0:y1,x0:x1],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST) for x in (a,b,c)]
    row=np.hstack(pan); hdr=np.zeros((20,row.shape[1],3),np.uint8)
    cv2.putText(hdr,f'{tag[-12:]} f{f}',(4,14),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1)
    rows.append(np.vstack([hdr,row]))
w=max(r.shape[1] for r in rows); rows=[np.pad(r,((0,0),(0,w-r.shape[1]),(0,0))) for r in rows]
leg=np.zeros((36,w,3),np.uint8)
cv2.putText(leg,'original | T62 bodies | T63 bodies (red = not strict, magenta = strict); truth green; cyan = output object (this run)',(4,14),cv2.FONT_HERSHEY_SIMPLEX,0.38,(255,255,255),1)
cv2.imwrite(out,np.vstack(rows+[leg])); print(out)
