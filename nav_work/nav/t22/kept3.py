"""t22/kept3.py ARM...: kept-visible per rec mean, (a) all visible (current metric), (b) excluding frames where the target has been still >= 3 s (user rule)."""
import sys, os, numpy as np
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'
TAGS=[f'{a}_l_s{s}' for a in ('t9b','t9f1','t9f2','t9f12') for s in (37,39,42)]
pk=lambda *c: next(x for x in c if os.path.exists(x))
for arm in sys.argv[1:]:
    A=[];B=[];D=[]
    for tag in TAGS:
        fz=np.load(pk(f'{N}/t22/sc/frames_{tag}_rp_{arm}_v19.npz',f'{N}/t19/truth/frames_{tag}_rp_{arm}_v19.npz'))
        vis,on=fz['vis'],fz['on']; n=len(vis); sp=np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:n]
        ss=np.zeros(n); c=0
        for i in range(n): c=c+1 if sp[i]<=0.1 else 0; ss[i]=c/15
        m=vis&(ss<3); A.append(100*on[vis].mean()); B.append(100*on[m].mean())
    print(f'{arm}: kept all-visible {np.mean(A):.1f}   kept excl. still>=3s {np.mean(B):.1f}')
