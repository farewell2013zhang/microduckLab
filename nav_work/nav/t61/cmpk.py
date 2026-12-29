"""t61/cmpk.py A_DIR B_DIR: compare chunk pkls with the same name (frames whose region sets differ)"""
import sys, glob, os, pickle, numpy as np
a, b = sys.argv[1], sys.argv[2]
for fb in sorted(glob.glob(f'{b}/*.pkl')):
    fa = f'{a}/{os.path.basename(fb)}'
    if not os.path.exists(fa): continue
    A = pickle.load(open(fa, 'rb'))['frames']; B = pickle.load(open(fb, 'rb'))['frames']
    nd = sum(1 for f in set(A) | set(B) if [p.tobytes() for _, p in A.get(f, [])] != [p.tobytes() for _, p in B.get(f, [])])
    print(os.path.basename(fb), 'frames', len(B), 'differ', nd)
