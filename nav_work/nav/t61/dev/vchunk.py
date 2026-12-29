import sys, pickle, numpy as np, cv2
sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t60'); from draw60 import unpack, half, panel
pk, td, out = sys.argv[1], sys.argv[2], sys.argv[3]; fr=[int(x) for x in sys.argv[4:]]
c=pickle.load(open(pk,'rb')); tag=c['tag']; ims=[]
for f in fr:
    cl=cv2.imread(f'{td}/truth/{tag}/{f:06d}.png',cv2.IMREAD_UNCHANGED); img=cv2.imread(f'{td}/root/t53/runs/{tag}_frames/{f:06d}.jpg')
    regs=[unpack(p) for o,p in c['frames'].get(f,[])]
    p=panel(img,regs,half(cl>=10),half((cl>=1)&(cl<=3)),[],[f'f{f} objs {[o for o,_ in c["frames"].get(f,[])]}'])
    ims.append(cv2.resize(p,None,fx=0.6,fy=0.6))
rows=[np.hstack(ims[i:i+3]) for i in range(0,len(ims),3)]; w=max(r.shape[1] for r in rows); rows=[cv2.copyMakeBorder(r,0,0,0,w-r.shape[1],0) for r in rows]
cv2.imwrite(out,np.vstack(rows))
