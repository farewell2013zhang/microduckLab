"""t12/cause_12.py VAR: design 055 T12a - causes of the remaining visible-wrong frames of replay variant VAR (after
why_12.py off ... VAR). Per wrong segment (why types) at its first visible-wrong frame a: target moving (truth speed>=0.05),
oracle/net blob on the target in the last 4 net frames (row 'or'), tracker coasting (misses>0), still frames, fast camera,
distance, px distance of the tracker point to the nearest truth pixel, box fraction cut by the image border.
Writes t12/cause_VAR.json + prints a bucket table (visible-wrong frames per bucket)."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8')
from load import load
from truth_8 import truth_v
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t12'; R9 = f'{N}/t9/runs'
var = sys.argv[1]
W = {r['tag']: r for r in json.load(open(f'{O}/why_12_off.json'))[var]}
rows = []
for tag, r in W.items():
    K = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{var}.jsonl')]
    Z = np.load(f'{R9}/{tag}.truth.npz'); Z = {k: Z[k] for k in Z.files}
    Fz = np.load(f'{O}/frames_{tag}_rp_{var}_v.npz'); vw = Fz['trk'] & Fz['vis'] & ~Fz['on']
    F = load(tag, R9)['F']
    for s in r['segs']:
        if s['nvw'] == 0: continue
        a0, b0 = s['i'], s['i'] + s['n']; a = a0 + int(np.argmax(vw[a0:b0]))
        orw = [K[j].get('or') for j in range(max(0, a - 8), a + 1)]; orw = [x for x in orw if x]
        blob = any(x[0] >= 40 and (x[1] or var == 'fullst') and (var not in ('rec', 'prec', 'base') or x[3] > 0) for x in orw) if orw else None
        u, v = K[a]['u'], K[a]['v']; bgr = cv2.imread(F['path'][a]); tm = truth_v(bgr, Z, a)[0]
        ys, xs = np.nonzero(tm); dpx = float(np.min(np.hypot(xs - u, ys - v))) if len(xs) and u is not None else None
        x0, x1, y0, y1 = Z['x0'][a], Z['x1'][a], Z['y0'][a], Z['y1'][a]
        aw = max(1.0, (x1 - x0) * (y1 - y0)); cut = 1 - max(0, min(x1, 359) - max(x0, 0)) * max(0, min(y1, 639) - max(y0, 0)) / aw
        bb = K[a]['bb']; bbr = None
        if bb is not None and len(xs): bbr = float((bb[2] - bb[0] + 1) * (bb[3] - bb[1] + 1) / max(1, (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)))
        rows.append(dict(tag=tag, i=a0, a=a, nvw=s['nvw'], ty=s['ty'], mv=bool(Z['speed'][a] >= 0.05), still_s=float(Z['still_s'][a]), blob=blob,
                         coast=K[a]['misses'] > 0, trk_still=K[a]['still'], fast=s['fast'], dist=float(Z['dist'][a]), npx=float(Z['npx_v'][a]),
                         dpx=dpx, cut=float(cut), bbr=bbr, path=K[a]['path']))
json.dump(rows, open(f'{O}/cause_{var}.json', 'w'), indent=0)
def bucket(x):
    if x['ty'] in ('fresh', 'relock'):
        return 'fresh/relock: target still (no blob)' if not x['mv'] else 'fresh/relock: target moving'
    if x['ty'] == 'switch': return 'switch'
    if x['ty'] == 'hidden': return 'hidden->visible (lock carried off target)'
    # slide
    if x['dpx'] is not None and x['dpx'] <= 40: return 'slide: point just off the box (<=40 px)'
    if not x['mv']: return 'slide: target still (no blob)'
    if not x['blob']: return 'slide: moving, no blob in last 4 net frames'
    return 'slide: moving with blob'
tot = sum(x['nvw'] for x in rows); B = {}
for x in rows: B.setdefault(bucket(x), [0, 0]); B[bucket(x)][0] += x['nvw']; B[bucket(x)][1] += 1
print(f'{var}: visible-wrong frames {tot} in {len(rows)} segs')
for k, (n, c) in sorted(B.items(), key=lambda kv: -kv[1][0]): print(f'  {k:48s} {n:5d} ({100*n/max(tot,1):4.1f}%)  {c} segs')
f = lambda m: sum(x['nvw'] for x in rows if m(x))
print(f"  [cross] fast cam {f(lambda x: x['fast'])}  dist<1m {f(lambda x: x['dist'] < 1)}  border cut>0.2 {f(lambda x: x['cut'] > 0.2)}  coast {f(lambda x: x['coast'])}  "
      f"target still {f(lambda x: not x['mv'])}  dpx<=40 {f(lambda x: x['dpx'] is not None and x['dpx'] <= 40)}  bbox>2x truth {f(lambda x: (x['bbr'] or 0) > 2)}")
