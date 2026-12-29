import sys; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53p')
import prb53 as P, numpy as np, cv2
tag='t42v_l_s217'; clip=P.M.Clip(tag); S=dict(np.load(f'{P.M.N}/t53/seg/{tag}.seg44.npz'))
n=P.frames('n_sp2',tag); p1=P.frames(sys.argv[1],tag); p2=P.frames('p2_sp2',tag)
U=lambda L: np.any(L,0) if L else None
for f in range(3930,3966,3):
    tm=P.LK.truth_half(S,clip.Z,f,P.R4); ys,xs=np.nonzero(tm)
    a=U(n.get(f,[])); b=U(p1.get(f,[])); c=U(p2.get(f,[]))
    miss = (a & ~b) if (a is not None and b is not None) else None
    s=f"f{f} truth c=({(xs.mean() if len(xs) else -1):.0f},{(ys.mean() if len(ys) else -1):.0f}) w={(np.ptp(xs) if len(xs) else 0)} h={(np.ptp(ys) if len(ys) else 0)} px={tm.sum()}"
    s+=f" n={0 if a is None else a.sum()} p1={0 if b is None else b.sum()} p2={0 if c is None else c.sum()}"
    if miss is not None and miss.sum()>0:
        my,mx=np.nonzero(miss); s+=f" p1-dropped={miss.sum()} at x{mx.min()}-{mx.max()} y{my.min()}-{my.max()}"
    print(s)
