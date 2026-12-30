import sys, os, pickle, glob
sys.argv = [sys.argv[0]] + sys.argv[1:]
import oos71 as O, common61b as C, numpy as np
st, tag, f0, f1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); IN = os.environ['IN']
clip = C.clip_of(st, tag)
for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
    A = pickle.load(open(fn, 'rb'))
    for f in range(max(f0, A['a']), min(f1, A['b']) + 1):
        v = A['frames'].get(f, []); allm = [C.up(p) for _, p in v]
        for j, (oi, p) in enumerate(v):
            ex = np.zeros(allm[j].shape, bool)
            for jj, mm in enumerate(allm):
                if jj != j: ex |= mm
            k, info = O.process(clip, f, allm[j], ex, None)
            print(f, oi, int(allm[j].sum()), None if k is None else int(k.sum()), info)
