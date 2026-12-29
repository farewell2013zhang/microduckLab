"""For still<3s visible frames of c3m3 (t28 c3c rows): when was the target last locked (on) before the stop began?"""
import numpy as np
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'
TAGS=[f'{a}_l_s{s}' for a in ('t9b','t9f1','t9f2','t9f12') for s in (37,39,42)]
B=[('locked at stop (<=0.2s)',0.2),('0.2-1s before',1),('1-3s before',3),('3-10s before',10),('>10s / never',1e9)]
C={b[0]:[0,0] for b in B}; V=0; EV={b[0]:0 for b in B}
for tag in TAGS:
    f=np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v19.npz'); vis,on=f['vis'].astype(bool),f['on'].astype(bool); n=len(vis)
    sp=np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:n]; st=sp<=0.1; V+=vis.sum()
    c=0; cat=None
    for i in range(n):
        if st[i]:
            if c==0:
                prev=np.nonzero(on[:i])[0]; gap=(i-prev[-1])/15.0 if len(prev) else 1e9
                cat=next(b[0] for b in B if gap<=b[1]); EV[cat]+=1
            c+=1
            if c/15.0<3 and vis[i]:
                C[cat][0]+=1; C[cat][1]+=int(on[i])
        else: c=0
print('c3m3 twin12, visible frames',V)
for b,_ in B:
    t,o=C[b]; print(f'{b:26s} stops {EV[b]:4d} still<3s visible {t:5d} on {100*o/max(t,1):5.1f}% lost {t-o:5d} ({100*(t-o)/V:4.1f}% of visible)')
