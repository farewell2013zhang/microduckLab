"""diag/ana.py PKL [sim|twin]: per frame truth-overlapping bodies: orig / bc body (area, on truth), strict; BC log lines"""
import sys, pickle
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; D=f'{N}/t63'
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', f'{N}/t59', D): sys.path.insert(0, p)
import numpy as np
import ref46 as M, render44 as R4, lk51 as LK, common61b as CB, truth59 as TR
TR.patch(M)
A=pickle.load(open(sys.argv[1],'rb')); tag=A['tag']
CB.setroot('sim', tag); M.N=f'{N}/t59/root'; clip=M.Clip(tag); S=TR.seg(tag); Z=clip.Z
uz=lambda b: np.unpackbits(b)[:M.H*M.W].reshape(M.H,M.W).astype(bool)
for f in range(A['a'], A['b']+1):
    tm=LK.truth_half(S,Z,f,R4); s=[]
    for x in A['B'][f]:
        m=uz(x['body']); on=(m&tm).sum()
        if on<10: continue
        o=uz(x['orig']) if x['orig'] is not None else None; t=uz(x['bctry']) if x.get('bctry') is not None else None
        s.append(f"{x['kind']}{'*' if x['strict'] else ''}{'c' if x.get('contra') else ''} {m.sum()}/{on}" + (f" (orig {o.sum()}/{(o&tm).sum()})" if o is not None else '') + (f" try {t.sum()}/{(t&tm).sum()}" if t is not None else ''))
    hit=[(oi,(uz(m)&tm).sum(),uz(m).sum()) for oi,m in A['frames'][f]]
    print(f"f{f} truth {tm.sum()} out {hit} | " + '; '.join(s))
