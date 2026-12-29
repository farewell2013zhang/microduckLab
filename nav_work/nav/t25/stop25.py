"""t22/stop22.py ARM: split lost-kept 'stopped' frames by how long the target has been still and whether it was locked when it stopped."""
import sys, json, os, numpy as np
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; arm=sys.argv[1]
TAGS=[f'{a}_l_s{s}' for a in ('t9b','t9f1','t9f2','t9f12') for s in (37,39,42)]
pk=lambda *c: next(x for x in c if os.path.exists(x))
C={}; V=0; VS=0; onS={}
for tag in TAGS:
    fz=np.load(pk(f'{N}/t25/sc/frames_{tag}_rp_{arm}_v19.npz', f'{N}/t24/sc/frames_{tag}_rp_{arm}_v19.npz',f'{N}/t22/sc/frames_{tag}_rp_{arm}_v19.npz',f'{N}/t19/truth/frames_{tag}_rp_{arm}_v19.npz'))
    vis,on=fz['vis'],fz['on']; n=len(vis)
    sp=np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:n]
    st=sp<=0.1; ss=np.zeros(n); lockedAtStop=np.zeros(n,bool); c=0
    for i in range(n):
        if st[i]:
            if c==0: L=bool(i>0 and on[max(0,i-3):i].any())
            c+=1; ss[i]=c/15.0; lockedAtStop[i]=L
        else: c=0
    V+=vis.sum()
    for i in range(n):
        if not vis[i] or not st[i]: continue
        b='<3s' if ss[i]<3 else ('3-10s' if ss[i]<10 else '>10s')
        k=(b,'lockedAtStop' if lockedAtStop[i] else 'notLockedAtStop')
        C.setdefault(k,[0,0]); C[k][0]+=1; C[k][1]+=int(on[i])
print(f'{arm}: visible frames {V}')
for k in sorted(C): print(f'  still {k[0]:6s} {k[1]:16s} visible {C[k][0]:6d}  on-target {100*C[k][1]/C[k][0]:5.1f}%  lost {C[k][0]-C[k][1]:6d} ({100*(C[k][0]-C[k][1])/V:4.1f}% of all visible)')
