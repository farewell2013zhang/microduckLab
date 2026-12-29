"""t17/a17d.py SUF: lock confidence from accumulated per-lock evidence (f17 log), leave-one-recording-out logistic model,
output gate simulated on all frames (conf of the last net frame carried). Prints AW/trk, vw, kept proxy per threshold."""
import sys, json, math, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t17'
RECS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
suf = sys.argv[1]
FN = ['chain', 'mem', 'hold', 'ns1', 'ns2', 'ns3', 'lage', 'em', 'wm', 'g', 'erel', 'tr', 'nstr_frac', 'nlocks30']
data = {}
for r in RECS:
    Z = np.load(f'{N}/frames_{r}_rp_{suf}_v.npz'); trk, on, vis = Z['trk'], Z['on'], Z['vis']
    T = [json.loads(l) for l in open(f'{N}/out/{r}.trk_rp_{suf}.jsonl')]
    F = {x['r']: x for x in map(json.loads, open(f'{N}/out/{r}.f17_rp_{suf}.jsonl'))}
    X, I = [], []; kind = 'net'; es = []; ws = []; age = 0; starts = []
    for i in range(len(trk)):
        x = F.get(i)
        if x is None or not (x['t'] or x['h']): continue
        if x['nl']: kind = x['fk'] if x['fk'] in ('chain', 'mem') else 'net'; es = []; ws = []; age = 0; starts.append(i)
        age += 1
        if x['e'] is not None: es.append(x['e'])
        if x['w'] is not None: ws.append(x['w'])
        g = x['g'] or 0.0; em = float(np.mean(es)) if es else 0.0
        X.append([kind == 'chain', kind == 'mem', x['h'], x['ns'] >= 1, x['ns'] >= 2, x['ns'] >= 3, math.log1p(age), em / 10, float(np.mean(ws)) if ws else 0.0,
                  g / 10, (em - g) / 10, x['tr'], sum(1 for e in es if e >= 4) / max(len(es), 1), sum(1 for s in starts if i - s < 300) / 5])
        I.append(i)
    data[r] = (np.array(X, float), np.array(I), trk, on, vis)
def fit(X, y, it=3000, lam=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = np.c_[(X - mu) / sd, np.ones(len(X))]; w = np.zeros(Xs.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Xs @ w)); w -= 0.5 * (Xs.T @ (p - y) / len(y) + lam * np.r_[w[:-1], 0])
    return mu, sd, w
P = {}
for r in RECS:
    tr = [q for q in RECS if q != r]
    X = np.concatenate([data[q][0] for q in tr]); y = np.concatenate([data[q][3][data[q][1]] for q in tr]).astype(float)
    mu, sd, w = fit(X, y)
    Xr, Ir, trk, on, vis = data[r]
    p = 1 / (1 + np.exp(-np.c_[(Xr - mu) / sd, np.ones(len(Xr))] @ w)) if len(Xr) else np.array([])
    pf = np.zeros(len(trk)); last = 0.0; k = 0
    for i in range(len(trk)):
        while k < len(Ir) and Ir[k] == i: last = p[k]; k += 1
        pf[i] = last if trk[i] else 0.0
        if not trk[i]: last = 0.0
    P[r] = pf
mu, sd, w = fit(np.concatenate([data[q][0] for q in RECS]), np.concatenate([data[q][3][data[q][1]] for q in RECS]).astype(float))
print('weights(all recs):', ' '.join(f'{n} {x:+.2f}' for n, x in zip(FN, w)), f'b {w[-1]:+.2f}')
for th in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6):
    aw = tk = vw = tv = 0; kp = []
    for r in RECS:
        _, _, trk, on, vis = data[r]; c = trk & (P[r] >= th) if th > 0 else trk
        aw += int((c & ~on).sum()); tk += int(c.sum()); vw += int((c & vis & ~on).sum()); tv += int((c & vis).sum()); kp.append(100 * (c & vis & on).sum() / max(vis.sum(), 1))
    print(f'th {th}: AW/trk {100*aw/max(tk,1):5.1f} vw {100*vw/max(tv,1):5.1f} kept {np.mean(kp):5.1f} trk {tk}')
