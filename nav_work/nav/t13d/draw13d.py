"""t13a/draw13.py ARM [TOPN]: original | result for the longest visible-wrong segments of each type (fresh / slide / relock /
switch / hidden) over the formal runs of ARM (t13a/why_13l_live.json, rows t13a/runs/TAG.live conv'd rows as scored).
Panels: frame a-6 (before), a (first wrong), a+10; green = truth target, red point/box = output lock ('hold' = the
stopped-target hold, blue). Out t13a/draw/wrong_types_ARM/TYPE_TAG_fA_vwN_nM.jpg (downscaled 0.5)."""
import sys, json, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8')
from load import load
from truth_8 import truth_v
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13d'; RD = f'{O}/runs'
arm = sys.argv[1]; TOP = int(sys.argv[2]) if len(sys.argv) > 2 else 2
W = json.load(open(f'{O}/why_13l_live.json'))
segs = [(t, s) for t, r in W.items() if t.startswith(arm + '_') for s in r['segs'] if s['nvw'] > 0]
dd = f'{O}/draw/wrong_types_{arm}'; os.makedirs(dd, exist_ok=True)
for ty in ('fresh', 'slide', 'relock', 'switch', 'hidden'):
    for tag, x in sorted([q for q in segs if q[1]['ty'] == ty], key=lambda q: -q[1]['nvw'])[:TOP]:
        K = [json.loads(l) for l in open(f'{RD}/{tag}.trk_live.jsonl')] if os.path.exists(f'{RD}/{tag}.trk_live.jsonl') else None
        Z = np.load(f'{RD}/{tag}.truth.npz'); Z = {k: Z[k] for k in Z.files}; F = load(tag, RD)['F']
        a = x['i']; pan = []
        for j in (max(0, a - 6), a, min(len(F['path']) - 1, a + 10)):
            bgr = cv2.imread(F['path'][j]); res = bgr.copy(); tm = truth_v(bgr, Z, j)[0]
            res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
            lab = f'f{j}'
            if K is not None and j < len(K):
                k = K[j]; hold = 'hold' in (k.get('tr') or [])
                col = (255, 0, 0) if hold else (0, 0, 255)
                if k.get('bb') and not hold: cv2.rectangle(res, tuple(k['bb'][:2]), tuple(k['bb'][2:]), col, 2)
                if k.get('u') is not None and k['st'] == 'track': cv2.circle(res, (int(k['u']), int(k['v'])), 6, col, -1)
                lab += f" {k['st']}{' hold' if hold else ''} {str(k.get('path',''))[:4]}"
            cv2.putText(res, lab, (4, 20), 0, 0.5, (255, 255, 255), 1)
            pan.append(np.hstack([bgr, res]))
        im = np.vstack([np.hstack(pan[:2]), np.hstack([pan[2], np.zeros_like(pan[2])])])
        im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        p = f"{dd}/{ty}_{tag}_f{a}_vw{x['nvw']}_n{x['n']}.jpg"; cv2.imwrite(p, im, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(p, '| dist %.2f fast %s' % (x['dist'], x['fast']))
