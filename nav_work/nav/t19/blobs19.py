"""t19/blobs19.py CACHEDIR TAG [EVERY=10]: net mover recall and static strong blob rate at TE (default 4) for one net cache.
Simplified T18 partB blob metric (partB needed truth-depth renders, deleted): blobs = connected components (>= 4 px, 8-conn) of
that cache's own net mask (pre F1 gate) at net res 90x160, score = mean of that cache's epi score over the blob; every EVERY-th
cached net frame. Labels from the T7v truth (truth_v): mover if >= 50 % inside truth mask +2 px; static if no pixel within +5 px;
else band (ignored). partB label fix approximated: frames with the mover < 1.2 m and no projected box skipped; blobs touching the
projected truth box + 8 px (full res) that are not mover -> unknown. Prints one line; appends nothing else."""
import sys, os, glob
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t9/vpy_t9')
for p in ('t7q', 't7g', 't7', 't15'): sys.path.insert(0, f'{N}/{p}')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, cv2
import common
from truth import truth_v
CD, tag = sys.argv[1], sys.argv[2]; EV = int(sys.argv[3]) if len(sys.argv) > 3 else 10
TE = float(os.environ.get('TE', '4'))
RUNS = f'{N}/t9/runs'; common.RUNS = RUNS; _ld = common.load; common.load = lambda t, runs=RUNS: _ld(t, runs)
NW, NH = 90, 160
TZ = np.load(f'{RUNS}/{tag}.truth.npz')
cidx = {}
for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
    z = np.load(f)
    for j in range(int(z['n'])): cidx[int(z[f'i_{j}'])] = (f, j)
keep = set(sorted(cidx)[::EV])
zc = {}


def cache(i):
    f, j = cidx[i]
    if f not in zc: zc.clear(); zc[f] = dict(np.load(f))
    z = zc[f]
    m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(z[f'shape_{j}']))].reshape(tuple(z[f'shape_{j}']))
    return m, z[f'scs_{j}'].astype(np.float32)


mv = [0, 0]; st = [0, 0]; nf = 0; nunk = 0
for fr in common.frames(tag, 0, None):
    i = fr['i']
    if i not in keep or fr['gap']: continue
    box = np.array([TZ[k][i] for k in ('x0', 'y0', 'x1', 'y1')], float)
    if TZ['dist'][i] < 1.2 and not np.isfinite(box).all(): continue
    tm, amb = truth_v(fr['bgr'], TZ, i)
    if amb: continue
    H0, W0 = fr['bgr'].shape[:2]
    tmn = cv2.resize(tm.astype(np.uint8), (NW, NH), interpolation=cv2.INTER_AREA) > 0
    tmd = cv2.dilate(tmn.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    tmd5 = cv2.dilate(tmn.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    bx = np.zeros((NH, NW), bool)
    if np.isfinite(box).all():
        sx, sy = NW / W0, NH / H0
        x0, y0, x1, y1 = int((box[0] - 8) * sx), int((box[1] - 8) * sy), int(np.ceil((box[2] + 8) * sx)), int(np.ceil((box[3] + 8) * sy))
        bx[max(y0, 0):max(y1 + 1, 0), max(x0, 0):max(x1 + 1, 0)] = True
    m_full, scs = cache(i); nf += 1
    mn = cv2.resize(m_full.astype(np.uint8), (NW, NH), interpolation=cv2.INTER_AREA) > 0
    nb, lb = cv2.connectedComponents(mn.astype(np.uint8), connectivity=8)
    for b in range(1, nb):
        bm = lb == b; a = int(bm.sum())
        if a < 4: continue
        strong = float(scs[bm].mean()) >= TE
        if (bm & tmd).sum() / a >= 0.5: mv[0] += 1; mv[1] += strong
        elif not (bm & tmd5).any():
            if (bm & bx).any(): nunk += 1; continue
            st[0] += 1; st[1] += strong
print(f'{tag} {os.path.basename(CD.rstrip("/"))} frames {nf} mover_blobs {mv[0]} strong {mv[1]} static_blobs {st[0]} strong {st[1]} unk {nunk} '
      f'recall {100 * mv[1] / max(mv[0], 1):.1f} static_strong {100 * st[1] / max(st[0], 1):.1f}')
