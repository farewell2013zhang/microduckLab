"""quick: for 'body not strict' misses, con px inside the hitting non-strict bodies (dilated 2) vs body perimeter length"""
import json, pickle, zlib, glob, os, sys, numpy as np, cv2
H, W = 320, 180
def uz(b): return np.unpackbits(np.frombuffer(zlib.decompress(b), np.uint8))[:H * W].reshape(H, W).astype(bool)
S = json.load(open(sys.argv[1])); rows = {f"{r['set']}|{r['tag']}|{r['f']}|{r['k']}": r for r in json.load(open(sys.argv[2]))}
DU = {}
for fn in glob.glob(sys.argv[3] + '/dump_*.pkl'):
    A = pickle.load(open(fn, 'rb')); DU.update({(A['tag'], f): d for f, d in A['dump'].items()})
out = []
for k, v in S.items():
    if v != 'body not strict': continue
    r = rows[k]; d = DU[(r['tag'], r['f'])]; con = uz(d['con'])
    best = 0
    for b in d['bodies']:
        m = uz(b['body']); ys, xs = np.nonzero(m)
        if not len(xs) or abs(xs.mean() - r['cx']) > 40 or abs(ys.mean() - r['cy']) > 40: continue
        bd = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        per = (bd & ~(cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)).sum()
        best = max(best, (con & bd).sum() / max(per, 1))
    out.append(best)
out = np.array(out); print(len(out), 'con density on the body band p25/50/75', np.percentile(out, [25, 50, 75]).round(3), '>= 0.1:', (out >= 0.1).sum(), '>= 0.2:', (out >= 0.2).sum())
