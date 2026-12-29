import sys, pickle, glob, zlib, json
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; D=f'{N}/t62'
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', f'{N}/t59', D): sys.path.insert(0, p)
import numpy as np
import ref46 as M, render44 as R4, lk51 as LK, common61b as CB, truth59 as TR
TR.patch(M)
tag=sys.argv[1]; FS=range(*map(int,sys.argv[2:5]))
CB.setroot('sim', tag); M.N=f'{N}/t59/root'; clip=M.Clip(tag); S=TR.seg(tag); Z=clip.Z
A=pickle.load(open(glob.glob(f'{D}/out/sets/m3x_sim/*/dump_{tag}_*.pkl')[0],'rb'))['dump']
def uz(b): return np.unpackbits(np.frombuffer(zlib.decompress(b), np.uint8))[:M.H*M.W].reshape(M.H,M.W).astype(bool)
print('P2', {k: M.P.get(k) for k in ('D0','DIRR','RFRAC')})
for f in FS:
    tm=LK.truth_half(S,Z,f,R4); d=A.get(f)
    if not d: continue
    for b in d['bodies']:
        m=uz(b['body']); on=(m&tm).sum()
        if on<10: continue
        x=b.get('x',{})
        ws=' '.join(f"[{int(w['win'][1])}: z{w.get('z',0):.1f} g{w.get('g',0):.1f} gr{w.get('grel',0):.1f} ag{w.get('agree',0):.2f} dr{w.get('dirr',0):.2f} {'OK' if w.get('ok') else 'x'}]" for w in x.get('wins',[]))
        tj=x.get('traj') or {}
        print(f"f{f} area{m.sum()} on{on} tex{x.get('ntex')} strict{int(b['strict'])} {ws} vote{x.get('vote')} traj{ {k:(round(v,2) if isinstance(v,float) else v) for k,v in tj.items()} }")
