"""t75/drawp75.py SET DBG75.pkl OUTDIR: prop75 diagnosis: original + truth (green) | big region hypotheses (random colours, white = boundaries)
| columns: atoms red = moving on its law, blue = static lag, grey = unknown; moving big hypotheses outlined cyan; candidates: yellow = accepted,
magenta = rejected (+ reason)."""
import sys, os, pickle
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t66'); sys.path.insert(0, f'{N}/t59')
import common61b as C, numpy as np, cv2
st, dp, od = sys.argv[1:4]; os.makedirs(od, exist_ok=True)
D = pickle.load(open(dp, 'rb')); cl = None; S = None
try: import truth59 as TR, lk51 as LK
except Exception: TR = None
S4 = 3; W3, H3 = C.W * S4, C.H * S4
def up(x): return cv2.resize(x, (W3, H3), interpolation=cv2.INTER_NEAREST)
def edges(l): return up((cv2.Laplacian(l.astype(np.float32), cv2.CV_32F) != 0).astype(np.uint8)) > 0
for d in D:
    if cl is None or cl.tag != d['tag']:
        cl = C.clip_of(st, d['tag'])
        try: S = TR.seg(d['tag'])
        except Exception: S = None
    g = d['g']; a = up(cl.img(g))
    if S is not None:
        try:
            t = LK.truth_half(S, cl.Z, g, C.R4).astype(np.uint8)
            cs, _ = cv2.findContours(cv2.resize(t, (W3, H3), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(a, cs, -1, (0, 255, 0), 1)
        except Exception: pass
    rng = np.random.RandomState(3); hc = rng.randint(50, 255, (d['nh'], 3)).astype(np.uint8); hv = up(hc[d['hyp']]); hv[edges(d['hyp'])] = 255
    n = d['n']; col = np.zeros((n, 3), np.uint8) + 110
    for r in range(n):
        if d['mov'][r]: col[r] = (0, 0, 255)
        elif d['nS'][r] >= 1: col[r] = (200, 90, 0)
    vm = up(col[d['lab']]); vm[edges(d['lab'])] = (255, 255, 255); b = cv2.addWeighted(a, 0.45, vm, 0.55, 0)
    for i, hj in enumerate(d['hcols']):
        if d['mov'][n + i]:
            cs, _ = cv2.findContours(up((d['hyp'] == hj).astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(b, cs, -1, (255, 255, 0), 2)
    for p in d['cands']:
        m = np.unpackbits(p['mask'])[:C.H * C.W].reshape(C.H, C.W).astype(np.uint8)
        cs, _ = cv2.findContours(up(m), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(b, cs, -1, (0, 255, 255) if p['why'] is None else (255, 0, 255), 2)
        cv2.putText(b, f"{p['why'] or 'PROP'} E{p['E']:.2f}", (int(p['c'][0] * S4) - 30, int(p['c'][1] * S4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    hdr = np.zeros((40, W3 * 3, 3), np.uint8)
    cv2.putText(hdr, f"{d['tag']} g{g} | original + truth (green) | T75 big region hypotheses ({d['nh']}, from {n} tex69 atoms)", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(hdr, "| atoms: red = moving on its law, blue = static lag, grey = unknown; cyan = moving whole hypothesis; yellow = accepted proposal, magenta = rejected (reason)", (5, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imwrite(f"{od}/{d['tag']}_{g}.jpg", np.vstack([hdr, np.hstack([a, hv, b])]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print('drew', len(D))
