"""t78/covpanel78.py ST TAG DBG75 OUTDIR [MINAREA] [G0-G1]: cover-test panels for candidates in a DBG75 pkl: g | regions (green intact,
red cut, blue not static, grey uniform/untestable; yellow = sliding T-junction lines) | g+k rotation-warped with the static-law prediction of the
tested regions' boundaries (cyan) and the candidate outline (white)."""
import sys, os, pickle, numpy as np, cv2
sys.argv, A = ['x'], sys.argv
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t78'); import prop78 as P, cov78 as CV
st, tag, dbg, od = A[1:5]; mina = int(A[5]) if len(A) > 5 else 300; g0, g1 = (map(int, A[6].split('-')) if len(A) > 6 else (0, 10 ** 9))
os.makedirs(od, exist_ok=True); clip = P.C.clip_of(st, tag)
def rgb(L): return cv2.cvtColor(np.clip(L, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
n = 0
for d in pickle.load(open(dbg, 'rb')):
    g = d['g']
    if d['tag'] != tag or not g0 <= g <= g1: continue
    lab = d['lab'].astype(np.int32)
    for j, c in enumerate(d['cands']):
        if c['area'] < mina: continue
        m = np.unpackbits(c['mask'])[:P.H * P.W].reshape(P.H, P.W).astype(np.uint8); mh = cv2.resize(m, (P.WW, P.WH), interpolation=cv2.INTER_AREA) > 0
        for k in (-8, 8):
            if not 0 <= g + k < clip.n: continue
            qx, qy, _, _ = P.warp_maps(clip, g, g + k, 0, 0, P.WW, P.WH, 0); L0 = P.half_lab(clip, g)
            L1w = cv2.remap(P.half_lab(clip, g + k), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            v, inf = CV.cover_test(L0, L1w, mh, lab, k=k)
            a = rgb(L0); b = a.copy(); cimg = rgb(L1w)
            for r, s in inf.get('R', {}).items():
                col = (0, 200, 0) if s.startswith('intact') else (0, 0, 255) if s.startswith('cut') else (255, 80, 0) if s.startswith('notstatic') else (150, 150, 150)
                rm = (lab == r) & ~mh; b[rm] = (0.5 * b[rm] + 0.5 * np.array(col)).astype(np.uint8)
                if 'H' in inf and inf['H'] is not None:
                    e = rm & ~(cv2.erode(rm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0); ys, xs = np.nonzero(e)
                    if len(ys):
                        qx_, qy_ = CV.hmap(inf['H'], ys, xs); ok = (qx_ >= 0) & (qx_ < P.WW) & (qy_ >= 0) & (qy_ < P.WH)
                        cimg[qy_[ok].astype(int), qx_[ok].astype(int)] = (255, 255, 0)
            for r1, r2 in inf.get('TJ', []):
                tj = CV.dil(lab == r1, 1) & CV.dil(lab == r2, 1) & ~mh; b[tj] = (0, 255, 255)
            cnt, _ = cv2.findContours(mh.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for im in (a, b, cimg): cv2.drawContours(im, cnt, -1, (255, 255, 255), 1)
            out = cv2.resize(np.hstack([a, b, cimg]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            cv2.putText(out, f'{tag} g{g} k{k} cand{j} {c["why"]} cover={v} test {inf.get("ntest")} cut {inf.get("ncut")} tj {inf.get("ntj")}', (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.imwrite(f'{od}/{tag}_{g}_c{j}_k{k}.jpg', out); n += 1
print('panels', n)
