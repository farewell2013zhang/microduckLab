"""t72/diagnew72.py TAG F0 F1 [FROMF]: NEW detector (t59 evalrun59 setup, t58 seg53 per-frame part) stage dump for frames F0..F1:
bodies per frame (kind, area, ok, strict-before-contra, contra verdict + why), contradicting px (W2=2 seed maps). Draws
t72/diag/new_<tag>_<f>.jpg = original | bodies (strict red, ok yellow, other grey; truth green) | contradicting px (red) / consistent (blue).
Raw cache from FROMF (default F0-12) so chained flows exist."""
import sys, os, json, shutil
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; ROOT = f'{D}/root'
T58 = f'{N}/t58'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, T58)
import eval53 as EV
import seg53 as SG0, con53 as CN
SG0.PS3['CEXT'] = 0; SG0.PS3.update(V1=1, V1U=0, V1A=1); SG0.PS3['W1'] = 1; CN.CP['W2'] = 2
import ref46 as M, render44 as R4, core51 as C, ref51 as R9
M.N = ROOT; M.RUNS = f'{ROOT}/t53/runs'; EV.N = ROOT; R4.RUNS = f'{ROOT}/t34/runs'
sys.path.insert(0, D); import truth59 as TR; TR.patch(M)
sys.path.insert(0, f'{N}/t51'); 
tag, f0, f1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); fr0 = int(sys.argv[4]) if len(sys.argv) > 4 else f0 - 12
p = f'{D}/vsim/K/{tag}.json'
if os.path.exists(p):
    KF = np.array(json.load(open(p))['K'], float); KH = KF.copy(); KH[:2] /= M.S2
    KH[0, 2] = (KF[0, 2] + 0.5) / M.S2 - 0.5; KH[1, 2] = (KF[1, 2] + 0.5) / M.S2 - 0.5; M.KF = KF.copy(); M.KH = KH.copy()
clip = M.Clip(tag); cd = f'{N}/t72/out/newcache_{tag}'; shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd)
import lk51 as LK
S = TR.seg(tag); Z = clip.Z
frames = list(range(fr0, f1 + 13))
if C.CX['CHAIN']:
    for f in frames: C.raw(clip, f, cd, True)
od = f'{N}/t72/diag'; SC = 2; H, W = M.H, M.W
for f in range(f0, f1 + 1):
    F = C.build_F(clip, f, cd, True)
    bl, lab, edge = R9.frame_bodies(F)
    CS = CN.maps(clip, F); C2 = CN.maps(clip, F, v2=True, v2rot=0.0)
    CS = dict(CS); CS['con'] = CS['con'] & C2['con']; CS['cons'] = CS['cons'] | C2['cons']
    img = clip.img(f); big = cv2.resize(img, (W * SC, H * SC)); t1 = big.copy(); t2 = big.copy() // 2
    tm = LK.truth_half(S, Z, f, R4)
    lines = []
    for i, b in enumerate(bl):
        st0 = bool(b['strict']); mv, inf_ = CN.body_test(None, CS, b['body'], excl=CN.seed_excl(CS, b['body'], lab, False))
        col = (0, 0, 255) if (st0 and mv) else ((0, 128, 255) if st0 else ((0, 255, 255) if b['ok'] else (150, 150, 150)))
        u = cv2.resize(b['body'].astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t1, cs, -1, col, 2)
        ys, xs = np.nonzero(b['body']); cv2.putText(t1, str(i), (int(xs.mean()) * SC, int(ys.mean()) * SC), 0, 0.6, col, 2)
        ov = int((b['body'] & tm).sum())
        lines.append(f"{f} body {i} kind {b['kind']} area {int(b['body'].sum())} truth {ov} ok {b['ok']} strict {st0} vw {b.get('vw')} dv {np.round(b['dv'], 2).tolist()} contra {mv} {dict((k, v) for k, v in inf_.items() if k in ('why', 'fcon', 'ncon', 'n', 'nshared', 'int', 'sides'))}")
    ys, xs = CS['ys'], CS['xs']
    for y, x, c, k in zip(ys, xs, CS['con'], CS['cons']):
        cv2.circle(t2, (x * SC, y * SC), 1, (0, 0, 255) if c else ((255, 128, 0) if k else (90, 90, 90)), -1)
    for t in (t1, t2):
        cs, _ = cv2.findContours(cv2.resize(tm.astype(np.uint8), (W * SC, H * SC), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(t, cs, -1, (0, 220, 0), 1)
    cv2.putText(big, f'{tag} {f}', (6, 20), 0, 0.6, (255, 255, 255), 2); cv2.putText(t1, 'bodies: red strict+contra, orange strict vetoed, yellow ok', (6, 20), 0, 0.45, (255, 255, 255), 1)
    cv2.putText(t2, 'px: red contradict, blue consistent', (6, 20), 0, 0.5, (255, 255, 255), 1)
    cv2.imwrite(f'{od}/new_{tag}_{f}.jpg', np.hstack([big, t1, t2]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print('\n'.join(lines), flush=True)
shutil.rmtree(cd, ignore_errors=True)
