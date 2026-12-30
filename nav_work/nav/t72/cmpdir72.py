"""t72/cmpdir72.py A B TAG...: compare chunk pickles (frames: list of (oi, packed mask)) of A vs B for the tags; prints frames / diffs."""
import sys, glob, pickle, os
import numpy as np
A, B, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
nf = nd = 0
for tag in tags:
    for fa in sorted(glob.glob(f'{A}/{tag}_*.pkl')):
        fb = f'{B}/{os.path.basename(fa)}'
        a = pickle.load(open(fa, 'rb'))['frames']; b = pickle.load(open(fb, 'rb'))['frames']
        for f in sorted(set(a) | set(b)):
            nf += 1; va, vb = a.get(f, []), b.get(f, [])
            same = len(va) == len(vb) and all(x[0] == y[0] and np.array_equal(np.asarray(x[1]), np.asarray(y[1])) for x, y in zip(va, vb))
            if not same:
                nd += 1
                if nd <= 10: print('diff', tag, f, [x[0] for x in va], [y[0] for y in vb])
print(f'repro frames {nf} diff {nd}')
