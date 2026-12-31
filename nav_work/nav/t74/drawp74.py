"""t74/drawp74.py SET DBG74.pkl OUTDIR: diagnosis drawing of prop74 region graphs: original + truth (green) | regions coloured by verdict
(red = moving on its law, blue = static at >= 2 lags, grey = unknown) + proposals (yellow outline, rejected: magenta + reason)."""
import sys, os, pickle
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t66'); sys.path.insert(0, f'{N}/t59')
import common61b as C, numpy as np, cv2
st, dp, od = sys.argv[1:4]; os.makedirs(od, exist_ok=True)
D = pickle.load(open(dp, 'rb')); cl = None; S = None
try:
    import truth59 as TR, lk51 as LK
except Exception: TR = None
S4 = 3
for d in D:
    if cl is None or cl.tag != d['tag']:
        cl = C.clip_of(st, d['tag'])
        try: S = TR.seg(d['tag'])
        except Exception: S = None
    g = d['g']; img = cl.img(g); a = cv2.resize(img, None, fx=S4, fy=S4, interpolation=cv2.INTER_NEAREST)
    if S is not None:
        try:
            t = LK.truth_half(S, cl.Z, g, C.R4).astype(np.uint8)
            cs, _ = cv2.findContours(cv2.resize(t, None, fx=S4, fy=S4, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(a, cs, -1, (0, 255, 0), 1)
        except Exception: pass
    lab = d['lab']; n = d['n']; col = np.zeros((n, 3), np.uint8) + 110
    for r in range(n):
        V = d['verd'].get(r, [])
        if d['mov'][r]: col[r] = (0, 0, 255)
        elif sum(1 for x in V if x[1] == 'S') >= 2: col[r] = (200, 90, 0)
        elif sum(1 for x in V if x[1] == 'M') >= 2: col[r] = (0, 140, 255)
    vm = col[lab]; vm = cv2.resize(vm, (C.W * S4, C.H * S4), interpolation=cv2.INTER_NEAREST)
    e = cv2.resize((cv2.Laplacian(lab.astype(np.float32), cv2.CV_32F) != 0).astype(np.uint8), (C.W * S4, C.H * S4), interpolation=cv2.INTER_NEAREST) > 0
    vm[e] = (255, 255, 255)
    b = cv2.addWeighted(a, 0.45, vm, 0.55, 0)
    for p in d['props']:
        m = np.unpackbits(p['mask'])[:C.H * C.W].reshape(C.H, C.W).astype(np.uint8)
        cs, _ = cv2.findContours(cv2.resize(m, None, fx=S4, fy=S4, interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(b, cs, -1, (0, 255, 255) if p['why'] is None else (255, 0, 255), 2)
        cv2.putText(b, f"{p['why'] or 'prop'} {p['area']} v{p['v'][0]:.1f},{p['v'][1]:.1f}", (int(p['c'][0] * S4), int(p['c'][1] * S4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    hdr = np.zeros((40, a.shape[1] * 2, 3), np.uint8)
    cv2.putText(hdr, f"{d['tag']} g{g} | left: original + truth (green) | right: regions red=moving on law, orange=M>=2 lags not law, blue=static, grey=unknown; yellow=proposal, magenta=rejected", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.imwrite(f"{od}/{d['tag']}_{g}.jpg", np.vstack([hdr, np.hstack([a, b])]), [cv2.IMWRITE_JPEG_QUALITY, 85])
print('drew', len(D))
