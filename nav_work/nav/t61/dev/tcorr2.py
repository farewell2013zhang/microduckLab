import sys, time, numpy as np, cv2
sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t61'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44'); sys.path.insert(0,'/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51')
import ref46 as M, corr61 as CR
R='/Users/samsung-pc/MicroduckLab/nav_work/nav/t60/root'; M.N=R; M.RUNS=f'{R}/t53/runs'
tag=sys.argv[1]; lags=[int(x) for x in sys.argv[2].split(',')]; fr=[int(x) for x in sys.argv[3:]]
clip=M.Clip(tag); TD='/Users/samsung-pc/MicroduckLab/nav_work/nav/t60/truth/'+tag; rng=np.random.default_rng(0)
for r in fr:
    cl=cv2.imread(f'{TD}/{r:06d}.png',cv2.IMREAD_UNCHANGED); an=cv2.resize((cl>=10).astype(np.uint8),(180,320),interpolation=cv2.INTER_NEAREST)>0
    neu=cv2.dilate(cv2.resize(((cl>=1)&(cl<=3)).astype(np.uint8),(180,320),interpolation=cv2.INTER_NEAREST),np.ones((5,5),np.uint8))>0
    ya,xa=np.nonzero(an); yb,xb=np.nonzero(~cv2.dilate(an.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)&~neu); sel=rng.choice(len(xb),min(3000,len(xb)),replace=False); yb,xb=yb[sel],xb[sel]
    yn,xn=np.nonzero(neu&~an); sel=rng.choice(len(xn),min(1500,len(xn)),replace=False) if len(xn) else []; yn,xn=yn[sel],xn[sel]
    out=[]
    for L in lags:
        t0=time.time()
        res=[CR.corr(clip,r,r+L,xs,ys) for xs,ys in ((xa,ya),(xb,yb),(xn,yn))]; dt=time.time()-t0
        f=[round(float(x[1].mean()),2) if len(x[1]) else -1 for x in res]; u=[round(float(x[2].mean()),2) if len(x[2]) else -1 for x in res]
        out.append(f'L{L}: fail an/bg/neu {f} unk {u} J {res[0][3].get("J")} pmax {res[0][3].get("pmax",0):.1f} {dt*1000:.0f}ms')
    print(r, len(xa), ' | '.join(out))
