"""diag/m3/drawy.py OUT F...: yard y61c: original | stage-1 mover px red, bounded-gain mover px yellow, con px cyan | bodies; truth green; 3x crop"""
import sys, pickle, glob, zlib
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; D=f'{N}/t62'
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', f'{N}/t59', D): sys.path.insert(0, p)
import numpy as np, cv2
import ref46 as M, common61b as CB
tag='y61c_l_s603'; out=sys.argv[1]; FS=[int(x) for x in sys.argv[2:]]
CB.setroot('yard61', tag); clip=M.Clip(tag)
A=pickle.load(open(glob.glob(f'{D}/out/sets/m3_yard/*/dump_{tag}_*.pkl')[0],'rb'))['dump']
def uz(b): return np.unpackbits(np.frombuffer(zlib.decompress(b), np.uint8))[:M.H*M.W].reshape(M.H,M.W).astype(bool)
def ol(im,m,c):
    cs,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(im,cs,-1,c,1)
rows=[]
for f in FS:
    cl=cv2.imread(f'{N}/t61/truth/{tag}/{f:06d}.png',cv2.IMREAD_UNCHANGED); tm=cv2.resize((cl==10).astype(np.uint8),(M.W,M.H),interpolation=cv2.INTER_NEAREST)>0
    img=clip.img(f); d=A.get(f,{})
    ys,xs=np.nonzero(tm); cx,cy=int(xs.mean()),int(ys.mean()); r=35
    x0,y0=max(cx-r,0),max(cy-r,0); x1,y1=min(cx+r,M.W),min(cy+r,M.H)
    a=img.copy(); ol(a,tm,(0,255,0))
    b=(img*0.6).astype(np.uint8)
    if 'mvb' in d: b[uz(d['mvb'])]=(0,255,255)
    if 'mv' in d: b[uz(d['mv'])]=(0,0,255)
    if 'con' in d: b[uz(d['con'])]=(255,255,0)
    ol(b,tm,(0,255,0))
    c=img.copy()
    for bd in d.get('bodies',[]):
        m=uz(bd['body']); c[m]=(c[m]*0.4+np.array((255,0,255) if bd['strict'] else (0,0,255))*0.6).astype(np.uint8)
    for m in d.get('s3',[]): ol(c,uz(m),(255,255,0))
    ol(c,tm,(0,255,0))
    s=lambda x: cv2.resize(x[y0:y1,x0:x1],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST)
    row=np.hstack([s(a),s(b),s(c)]); hdr=np.zeros((22,row.shape[1],3),np.uint8)
    cv2.putText(hdr,f'y61c f{f}: original | mover px red, bounded-gain yellow, con cyan | bodies red/magenta, S3 cyan; truth green',(4,15),cv2.FONT_HERSHEY_SIMPLEX,0.35,(255,255,255),1)
    rows.append(np.vstack([hdr,row]))
w=max(r.shape[1] for r in rows); rows=[np.pad(r,((0,0),(0,w-r.shape[1]),(0,0))) for r in rows]
cv2.imwrite(out,np.vstack(rows)); print(out)
