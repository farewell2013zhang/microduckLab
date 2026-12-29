"""t28/fit28.py SUF: chain evidence score weights (logistic, standardised) on 3 online cues of the chain's hits:
  x1 = log1p(mean(e / (q99 + 1)))  epi of the blob relative to the frame's still-scene noise (p99 of scs outside the raw net mask)
  x2 = mean camera turn (deg/frame, sensor step) at the hits
  x3 = gap rate = missed net frames / (missed + hits)
Writes res/w28.json: per held-out tag the weights fitted on the other 11 (LORO, used in the offline replay) and 'all' (for online)."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t28'); from ch28 import auc
from loro28 import fit
O = json.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t28/res/ch28_{sys.argv[1]}x.json'))
def x(o):
    f = o['f']; return [float(np.log1p(f.get('e_nu99', 0.0))), f.get('rot_mean', 0.0), f['gaps'] / (f['gaps'] + f['nh'])]
X = np.array([x(o) for o in O]); y = np.array([o['right'] for o in O], float); wt = np.array([o['ON'] if o['right'] else o['W'] for o in O], float) + 1
tags = sorted({o['tag'] for o in O}); Wj = {}; P = np.zeros(len(O))
for t in tags + ['all']:
    te = np.array([o['tag'] == t for o in O]); mu = X[~te].mean(0); sd = X[~te].std(0) + 1e-9
    b = fit((X[~te] - mu) / sd, y[~te], np.ones((~te).sum()))
    Wj[t] = dict(mu=mu.tolist(), sd=sd.tolist(), b=b.tolist())
    if t != 'all': P[te] = 1 / (1 + np.exp(-np.hstack([(X[te] - mu) / sd, np.ones((te.sum(), 1))]) @ b))
json.dump(Wj, open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t28/res/w28.json', 'w'), indent=1)
r, w = P[y == 1], P[y == 0]
print('LORO AUC %.2f fw %.2f' % (auc(r, w), auc(r, w, wt[y == 1], wt[y == 0])))
for th in (0.2, 0.3, 0.4):
    print(f'p<{th}: right {int((r < th).sum())} ON {int(wt[y == 1][r < th].sum())}  wrong {int((w < th).sum())} W {int(wt[y == 0][w < th].sum())}')
print('all-data weights (standardised; + = more likely right):', [round(v, 2) for v in Wj['all']['b']], 'mu', [round(v, 2) for v in Wj['all']['mu']], 'sd', [round(v, 2) for v in Wj['all']['sd']])
