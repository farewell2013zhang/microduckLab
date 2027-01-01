import sys, os, pickle, time, numpy as np
os.environ['STCDBG'] = '1'
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t79'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import post79 as P, common61b as C
for kv in sys.argv[1].split(','):
    k, v = kv.split('='); P.QP[k] = float(v)
st, tag, pk = sys.argv[2:5]; A = pickle.load(open(pk, 'rb')); clip = C.clip_of(st, tag)
for f in [int(x) for x in sys.argv[5:]]:
    v = A['frames'][f]; ms = [P.up(p) for _, p in v]
    for j, (oi, p) in enumerate(v):
        ex = np.zeros((P.WH, P.WW), bool)
        for jj, m2 in enumerate(ms):
            if jj != j: ex |= P.half(m2)
        t0 = time.time(); r = P.stc(clip, f, ms[j], ex)
        print(f, oi, int(P.half(ms[j]).sum()), f'{time.time()-t0:.2f}s', None if r is None else {k: v_ for k, v_ in r.items() if k != 'mask'})
