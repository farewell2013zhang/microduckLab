"""t28/loro28.py SUF: leave-one-recording-out logistic on online-available chain cues; AUC (count / frame-weighted) and the W/ON removed at
p(right) thresholds. Features standardised on the training part."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t28'); from ch28 import auc
O = json.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t28/res/ch28_{sys.argv[1]}x.json'))
SETS = {'all': ['e_nu99', 'rot_mean', 'cam_trv', 'gaps', 'tex', 'still_strong', 'e_fl', 'speed', 'w_mean', 'light', 'larea'],
        'nu+rot+gaps': ['e_nu99', 'rot_mean', 'gaps'], 'nu+gaps': ['e_nu99', 'gaps', 'still_strong'], 'e+rot': ['e_mean', 'rot_mean'],
        'nu': ['e_nu99'], 'rot': ['rot_mean'], 'still+e': ['e_mean', 'still_strong', 'gaps', 'tex']}
for o in O: o['f']['larea'] = float(np.log(max(o['f']['area_med'], 1))); o['f']['e_nu99'] = float(np.log1p(o['f'].get('e_nu99', 0))); o['f']['e_fl'] = float(np.log1p(max(o['f'].get('e_fl', 0), 0)))
def fit(X, y, w, it=3000, lr=0.1, l2=1e-2):
    b = np.zeros(X.shape[1] + 1); Xb = np.hstack([X, np.ones((len(X), 1))])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Xb @ b)); g = Xb.T @ (w * (p - y)) / w.sum() + l2 * np.r_[b[:-1], 0]; b -= lr * g
    return b
tags = sorted({o['tag'] for o in O})
if __name__ != "__main__": SETS = {}
for name, F in SETS.items():
    X = np.array([[o['f'].get(k, 0.0) for k in F] for o in O]); y = np.array([o['right'] for o in O], float)
    wt = np.array([o['ON'] if o['right'] else o['W'] for o in O], float) + 1
    P = np.zeros(len(O))
    for t in tags:
        te = np.array([o['tag'] == t for o in O]); mu = X[~te].mean(0); sd = X[~te].std(0) + 1e-9
        b = fit((X[~te] - mu) / sd, y[~te], np.ones((~te).sum()))
        P[te] = 1 / (1 + np.exp(-np.hstack([(X[te] - mu) / sd, np.ones((te.sum(), 1))]) @ b))
    r = P[y == 1]; w = P[y == 0]
    s = f'{name:12s} AUC {auc(r, w):.2f} fw {auc(r, w, wt[y == 1], wt[y == 0]):.2f} |'
    for th in (0.3, 0.4, 0.5):
        s += f' p<{th}: right {int((r < th).sum())} ON {int(wt[y == 1][r < th].sum())} wrong {int((w < th).sum())} W {int(wt[y == 0][w < th].sum())} |'
    print(s)
