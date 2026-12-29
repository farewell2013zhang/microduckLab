"""diag/m3/bodies.py TAG F0 F1 STEP: verify tests of stage-1 bodies on the truth mover (sim, DUMP pkl)"""
import sys, pickle, glob, zlib, json
N='/Users/samsung-pc/MicroduckLab/nav_work/nav'; D=f'{N}/t62'
for p in (f'{N}/t58', f'{N}/t53/e51', f'{N}/seg44', f'{N}/t59', D): sys.path.insert(0, p)
import numpy as np, cv2
import ref46 as M, render44 as R4, lk51 as LK, common61b as CB, truth59 as TR
TR.patch(M)
tag=sys.argv[1]; f0,f1,st=map(int,sys.argv[2:5])
CB.setroot('sim', tag); M.N=f'{N}/t59/root'; clip=M.Clip(tag); S=TR.seg(tag); Z=clip.Z
A=pickle.load(open(glob.glob(f'{D}/out/sets/m3_sim/*/dump_{tag}_*.pkl')[0],'rb'))['dump']
def uz(b): return np.unpackbits(np.frombuffer(zlib.decompress(b), np.uint8))[:M.H*M.W].reshape(M.H,M.W).astype(bool)
for f in range(f0,f1+1,st):
    tm=LK.truth_half(S,Z,f,R4); d=A.get(f)
    if d is None: print(f,'no dump'); continue
    con=uz(d['con']).sum() if 'con' in d else -1
    print(f'f{f} truth {tm.sum()} con_on_truth {(uz(d["con"])&tm).sum() if "con" in d else -1} s1 {[int((uz(m)&tm).sum()) for m in d.get("s1",[])]} s3 {[int((uz(m)&tm).sum()) for m in d["s3"]]}')
    for b in d['bodies']:
        m=uz(b['body']); on=(m&tm).sum()
        if on<10: continue
        t={k:v for k,v in b['tests'].items()}
        print(f'   body area {m.sum()} on {on} ok {b["ok"]} strict {b["strict"]} why {b["why"]} tests {json.dumps(t)[:400]}')
