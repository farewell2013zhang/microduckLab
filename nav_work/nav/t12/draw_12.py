"""t12/draw_12.py VAR: original | result for the largest wrong segment of the top-3 buckets in cause_VAR.json (first visible-wrong
frame a; also a-6 for context): green = truth target, red box/point = tracker lock. Out t12/draw/VAR_oracle/."""
import sys, json, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8')
from load import load
from truth_8 import truth_v
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t12'; R9 = f'{N}/t9/runs'
var = sys.argv[1]; rows = json.load(open(f'{O}/cause_{var}.json'))
sys.argv = ['x', var]
src = open(f'{O}/cause_12.py').read(); bsrc = 'def bucket' + src.split('def bucket')[1].split('\ntot = ')[0]; exec(bsrc)
best = {}
for x in rows:
    b = bucket(x)
    if b not in best or x['nvw'] > best[b]['nvw']: best[b] = x
top = sorted(best.items(), key=lambda kv: -sum(r['nvw'] for r in rows if bucket(r) == kv[0]))[:3]
dd = f'{O}/draw/{var}_oracle'; os.makedirs(dd, exist_ok=True)
for b, x in top:
    tag = x['tag']; K = [json.loads(l) for l in open(f'{O}/out/{tag}.trk_rp_{var}.jsonl')]
    Z = np.load(f'{R9}/{tag}.truth.npz'); Z = {k: Z[k] for k in Z.files}; F = load(tag, R9)['F']
    pan = []
    for j in (x['a'] - 6, x['a'], x['a'] + 10):
        bgr = cv2.imread(F['path'][j]); res = bgr.copy(); tm = truth_v(bgr, Z, j)[0]
        res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
        k = K[j]
        if k['bb']: cv2.rectangle(res, tuple(k['bb'][:2]), tuple(k['bb'][2:]), (0, 0, 255), 2)
        if k['u'] is not None and k['st'] == 'track': cv2.circle(res, (int(k['u']), int(k['v'])), 6, (0, 0, 255), -1)
        cv2.putText(res, f"f{j} {k['st']} blob={(k.get('or') or [0])[0]}", (4, 20), 0, 0.5, (255, 255, 255), 1)
        pan.append(np.hstack([bgr, res]))
    im = np.vstack([np.hstack(pan[:2]), np.hstack([pan[2], np.zeros_like(pan[2])])])
    im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    nm = b.split(':')[0].replace('/', '_') + '_' + b.split(':')[1].strip().split(' ')[0] if ':' in b else b.split(' ')[0]
    p = f"{dd}/{nm}_{tag}_f{x['a']}_vw{x['nvw']}.jpg"; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(p, '|', b, '| dist %.2f cut %.2f mv %s dpx %s' % (x['dist'], x['cut'], x['mv'], x['dpx']))
