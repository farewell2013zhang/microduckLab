import sys, time, numpy as np, cv2
sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t61'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51')
import ref46 as M, corr61 as CR
R='/Users/samsung-pc/MicroduckLab/nav_work/nav/t60/root'; M.N=R; M.RUNS=f'{R}/t53/runs'
tag=sys.argv[1]; fr=[int(x) for x in sys.argv[2:]]
clip=M.Clip(tag); TD='/Users/samsung-pc/MicroduckLab/nav_work/nav/t60/truth/'+tag
for r in fr:
    cl=cv2.imread(f'{TD}/{r:06d}.png',cv2.IMREAD_UNCHANGED); an=cv2.resize((cl>=10).astype(np.uint8),(180,320),interpolation=cv2.INTER_AREA)>0
    neu=cv2.resize(((cl>=1)&(cl<=3)).astype(np.uint8),(180,320),interpolation=cv2.INTER_AREA)>0
    out=[]
    for k in (r-2,r-1,r+1,r+2):
        t0=time.time(); m,f,u,inf=CR.corr_map(clip,r,k); dt=time.time()-t0
        out.append((k-r, int((f&an).sum()), int(an.sum()), int((f&~an&~neu).sum()), int((f&neu).sum()), int(u.sum()), inf.get('J'), round(inf.get('pmax',0),1), round(dt*1000)))
    print(r, out)
