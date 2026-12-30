"""t67/dbg_hold.py SET TAG INDIR OBJ F0 DIR: run hold67.hold() for one anchor with DH debug prints."""
import sys, os, glob, pickle
os.environ['DHDBG'] = '1'
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t67'); import hold67 as HH, numpy as np
C = HH.C; st, tag, IN, oi, f0, dr = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
clip = C.clip_of(st, tag); Hd = HH.Holder(clip)
for fn in sorted(glob.glob(f'{IN}/{tag}_*.pkl')):
    A = pickle.load(open(fn, 'rb'))
    if A['a'] <= f0 <= A['b']: break
tr = {}; CONF = {}; CONFI = {}
for f, v in A['frames'].items():
    for o, p in v:
        u = C.up(p); tr.setdefault(o, {})[f] = u; CONF.setdefault(f, []).append(u); CONFI.setdefault(f, []).append((o, u))
BS = dict(calls=0, rem=0, add=0, unkf=0, untest=0, lead=0, trail=0)
held, ev = HH.hold(Hd, tr[oi], oi, f0, dr, A['a'], A['b'], lambda g: CONF.get(g, []), BS, confi=CONFI)
print('RESULT n', ev['n'], 'nd', ev.get('nd'), 'why', ev['why']); print('steps', ev.get('dsteps'))
