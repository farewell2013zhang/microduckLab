"""t61/combo61.py MAIN ALL EXTRAS OUT: derive a variant's chunk outputs from one run with every flag (ALL = NEW+..+S3+S4 run with OVX=0, i.e.
S3 / S4 objects added without looking at the main objects). MAIN = a chunk dir whose objects are the main (seed + carry) objects (e.g.
t59 NEW, or 'self' = ALL without its S3 / S4 objects); EXTRAS = '' | S3 | S4 | S3+S4: those objects of ALL (identified from the chunk logs
'S3 object k' / 'S4 object k') are added on every frame where they do not overlap the union of the main regions by >= OVX (0.3, the seeds61
default) of their area, or lie (>= OVX) within NEAR = 10 half px of a main region (that mover's own edge / shadow fragments). Bit-identical to running the variant directly because S3 / S4 never change the main objects (checked on dev)."""
import sys, os, glob, pickle, re
import numpy as np, cv2
NEAR = 10
main, alld, extras, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]; ex = [e for e in extras.split('+') if e]; OVX = 0.3
os.makedirs(out, exist_ok=True)
def up(p): return np.unpackbits(p)[:320 * 180].astype(bool)
n = 0
for fa in sorted(glob.glob(f'{alld}/*.pkl')):
    if os.path.basename(fa).startswith('s4rej'): continue
    A = pickle.load(open(fa, 'rb'))
    src = {}
    for l in A['logs']:
        m = re.match(r'(S3|S4) object (\d+):', l)
        if m: src[int(m.group(2))] = m.group(1)
    if main == 'self': M = A; mainobj = lambda oi: oi not in src
    else:
        fm = f'{main}/{os.path.basename(fa)}'
        if not os.path.exists(fm): continue
        M = pickle.load(open(fm, 'rb')); mainobj = lambda oi: True
    fr = {}
    for f in range(A['a'], A['b'] + 1):
        base = [(oi, p) for oi, p in M['frames'].get(f, []) if mainobj(oi)]
        U = np.zeros(320 * 180, bool)
        for _, p in base: U |= up(p)
        # fragments within NEAR px of a main region but not inside it are that mover's own edges / shadow: owned by the main object
        Ud = cv2.dilate(U.reshape(320, 180).astype(np.uint8), np.ones((2 * NEAR + 1,) * 2, np.uint8)).ravel() > 0
        add = []
        for oi, p in A['frames'].get(f, []):
            if src.get(oi) in ex:
                m = up(p)
                if (m & U).sum() < OVX * m.sum() and not ((m & Ud).sum() >= OVX * m.sum()): add.append((10000 + oi, p))
        fr[f] = base + add
    C = dict(A); C['frames'] = fr; C['combo'] = (main, extras)
    pickle.dump(C, open(f'{out}/{os.path.basename(fa)}', 'wb')); n += 1
print('combo', main, extras, '->', out, n, 'chunks')
