"""t71/diag71.py SET TAG F0 F1 [STEP]: diagnosis strip per frame: original | NEW | C12_S3 | C12_S4 | C12_S3+S4 (detector out) | T70 final.
Each detected region drawn with its own colour + id; green = truth. SET fresh59 | sim. Output t71/draw/diag/<tag>_<f>.jpg + region table on stdout."""
import sys, os, glob, pickle
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t59'); import sc59
import truth59 as TR
import numpy as np, cv2
import ref46 as M, lk51 as LK, render44 as R4
st, tag, f0, f1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); step = int(sys.argv[5]) if len(sys.argv) > 5 else 1
EXTRA = os.environ.get('EXTRA')   # optional name=dir extra column (T71)
REF = f'{N}/t59/out/sets/{st}/NEW'; I = f'{N}/t61e/out/final/{st}/main1'
COLS = [('NEW', REF), ('C12_S3', f'{I}/C12_S3'), ('C12_S4', f'{I}/C12_S4'), ('S3+S4 det', f'{I}/C12_S3+S4'), ('T70 final', f'{N}/t70/out/final_T70/{st}')]
if EXTRA:
    for e in EXTRA.split(','): k, v = e.split('='); COLS.append((k, v))
def up(p): return np.unpackbits(p)[:M.H * M.W].reshape(M.H, M.W).astype(bool)
def load(d):
    FR = {}
    for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        for f, v in c['frames'].items():
            if f0 - 2 <= f <= f1 + 2: FR[f] = [(oi, up(p)) for oi, p in v]
    return FR
FRS = [load(d) for _, d in COLS]
clip = M.Clip(tag); S = TR.seg(tag); Z = clip.Z
PAL = [(255, 0, 255), (0, 165, 255), (255, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (128, 0, 255), (0, 128, 128)]
SC = 2; od = f'{N}/t71/draw/diag'; os.makedirs(od, exist_ok=True)
for f in range(f0, f1 + 1, step):
    img = clip.img(f); tm = LK.truth_half(S, Z, f, R4)
    big = cv2.resize(img, (M.W * SC, M.H * SC)); tiles = []
    t0 = big.copy(); cv2.putText(t0, f'{tag} f{f}', (6, 20), 0, 0.6, (255, 255, 255), 2); tiles.append(t0)
    for (nm, _), FR in zip(COLS, FRS):
        t = big.copy(); info = []
        for k, (oi, m) in enumerate(FR.get(f, [])):
            c = PAL[k % len(PAL)]; u = cv2.resize(m.astype(np.uint8), (M.W * SC, M.H * SC), interpolation=cv2.INTER_NEAREST)
            t[u > 0] = (t[u > 0] * 0.55 + np.array(c) * 0.45).astype(np.uint8)
            cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, cs, -1, c, 2)
            info.append(f'{oi}:{int(m.sum())}')
        cs, _ = cv2.findContours(cv2.resize(tm.astype(np.uint8), (M.W * SC, M.H * SC), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(t, cs, -1, (0, 220, 0), 2)
        cv2.putText(t, nm, (6, 20), 0, 0.6, (255, 255, 255), 2); cv2.putText(t, ' '.join(info)[:60], (6, M.H * SC - 8), 0, 0.45, (255, 255, 255), 1)
        tiles.append(t)
    n = len(tiles); cols = 3; rows = (n + cols - 1) // cols
    while len(tiles) < rows * cols: tiles.append(np.zeros_like(big))
    out = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
    cv2.imwrite(f'{od}/{tag}_{f}.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f, 'truth', int(tm.sum()), ' | '.join(f'{nm}: ' + ','.join(f'{oi}:{int(m.sum())}' for oi, m in FR.get(f, [])) for (nm, _), FR in zip(COLS, FRS)))
