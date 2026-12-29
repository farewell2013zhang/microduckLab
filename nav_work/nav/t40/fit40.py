"""t40/fit40.py: design 055 T40 - fit the unified lock-birth score on the NEW twin 12 (LORO), pick model + threshold by the rule in
HANDOFF.md, write models and the exact output proxy tables.
  fit40.py fit      -> res/fit40.md (AUCs, threshold grid on LORO scores, precision/recall vs the 5 % goal), res/select.txt, res/model_L.json,
                       res/model_G.json (refit on all 12), res/loro40.npz
  fit40.py proxy SET MODEL THR  -> proxy table of the deployed model on SET (new|old) (gating applied to the logged features)
Data: t40/out/TAG.bslog.npz (BSCORE=log rows of c3m3; 0 row diffs to c3c), rows t28/out/TAG.trk_rp_c3c.jsonl (lock ids),
truth/scores t28/sc/frames_TAG_rp_c3c_v38.npz (trk, on, vis), speed t19/truth/TAG.truth19.npz (fair36 masks)."""
import sys, os, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t40/res'
sys.path.insert(0, f'{N}/t36'); sys.path.insert(0, f'{N}/t40'); import fair36 as F36, bscore40 as B
A = 15


def tags(s):
    p = 't9n' if s == 'new' else 't9'
    return [f'{p}{a}_l_s{x}' for a in ('b', 'f1', 'f2', 'f12') for x in (37, 39, 42)]


def load(tag):
    z = np.load(f'{N}/t40/out/{tag}.bslog.npz'); sc = np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v38.npz')
    trk, on, vis = sc['trk'].astype(bool), sc['on'].astype(bool), sc['vis'].astype(bool); n = len(trk)
    ids = np.full(n, -1)
    for k, l in enumerate(open(f'{N}/t28/out/{tag}.trk_rp_c3c.jsonl')):
        if k >= n: break
        r = json.loads(l)
        if r['st'] == 'track': ids[k] = r['id']
    assert (ids >= 0).sum() == trk.sum(), tag
    sp = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:n]; k3, fk, fk2, mov = F36.masks(vis, sp)
    # per lock: first frame, frame list
    L = {}
    for i in np.nonzero(ids >= 0)[0]:
        L.setdefault(int(ids[i]), []).append(i)
    lk = {l: np.array(f) for l, f in L.items()}
    S = dict(tag=tag, x=z['x'], id=z['id'], age=z['age'], kind=z['kind'], i=z['i'], trk=trk, on=on, vis=vis, k3=k3, fk=fk, fk2=fk2, locks=lk)
    # weights: on / W frames of the lock from age a on, / number of logged ages of that lock
    nage = {l: int((z['id'] == l).sum()) for l in lk}
    wp = np.zeros(len(z['id'])); wn = np.zeros(len(z['id']))
    for j, (l, a) in enumerate(zip(z['id'], z['age'])):
        f = lk[int(l)][a:]; wp[j] = on[f].sum() / nage[int(l)]; wn[j] = (~on[f]).sum() / nage[int(l)]
    S['wp'], S['wn'] = wp, wn
    # birth-level label (age 0): on frames vs W frames over the lock life
    return S


def auc_w(s, wp, wn):
    o = np.argsort(s, kind='mergesort'); s, wp, wn = s[o], wp[o], wn[o]
    # P(score of a right frame > score of a wrong frame), ties half
    u, inv = np.unique(s, return_inverse=True); P = np.bincount(inv, wp); Nn = np.bincount(inv, wn)
    cn = np.cumsum(Nn) - Nn
    return float((P * (cn + 0.5 * Nn)).sum() / max(P.sum() * Nn.sum(), 1e-9))


# ------------------------------------------------------------------ models
def fit_logit(X, wp, wn, lam=1.0):
    mu = X.mean(0); sd = X.std(0); sd[sd < 1e-6] = 1.0; Z = (X - mu) / sd
    Z2 = np.r_[Z, Z]; y = np.r_[np.ones(len(Z)), np.zeros(len(Z))]; w = np.r_[wp, wn]; keep = w > 0; Z2, y, w = Z2[keep], y[keep], w[keep]
    Zb = np.c_[Z2, np.ones(len(Z2))]; beta = np.zeros(Zb.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(Zb @ beta, -30, 30))); g = Zb.T @ (w * (p - y)); g[:-1] += lam * beta[:-1]
        Hh = (Zb * (w * p * (1 - p))[:, None]).T @ Zb; Hh[np.arange(len(beta) - 1), np.arange(len(beta) - 1)] += lam
        st = np.linalg.solve(Hh + 1e-9 * np.eye(len(beta)), g); beta -= st
        if np.abs(st).max() < 1e-7: break
    return dict(type='logit', feat=B.FEAT, mu=mu.tolist(), sd=sd.tolist(), w=beta[:-1].tolist(), b=float(beta[-1]))


def fit_gbm(X, wp, wn, rounds=80, lr=0.1, nb=16, lam=1.0):
    X2 = np.r_[X, X]; y = np.r_[np.ones(len(X)), np.zeros(len(X))]; w = np.r_[wp, wn]; keep = w > 0; X2, y, w = X2[keep], y[keep], w[keep]
    th = [np.unique(np.quantile(X2[:, f], np.linspace(0, 1, nb + 1)[1:-1])) for f in range(X2.shape[1])]
    Bn = np.stack([np.searchsorted(th[f], X2[:, f], side='left') for f in range(X2.shape[1])], 1)   # x <= th[b] <-> bin <= b
    p0 = np.clip((w * y).sum() / w.sum(), 1e-4, 1 - 1e-4); base = float(np.log(p0 / (1 - p0))); F = np.full(len(y), base); trees = []

    def best(idx, g, h):
        bg = (-1, None, None)
        G, Hs = g[idx].sum(), h[idx].sum()
        for f in range(Bn.shape[1]):
            if not len(th[f]): continue
            gb = np.bincount(Bn[idx, f], g[idx], minlength=len(th[f]) + 1); hb = np.bincount(Bn[idx, f], h[idx], minlength=len(th[f]) + 1)
            gl = np.cumsum(gb)[:-1]; hl = np.cumsum(hb)[:-1]
            gain = gl ** 2 / (hl + lam) + (G - gl) ** 2 / (Hs - hl + lam) - G ** 2 / (Hs + lam)
            gain[(hl < 1) | (Hs - hl < 1)] = -1
            k = int(np.argmax(gain))
            if gain[k] > bg[0]: bg = (gain[k], f, k)
        return bg
    for _ in range(rounds):
        p = 1 / (1 + np.exp(-F)); g = w * (p - y); h = w * p * (1 - p)
        allidx = np.arange(len(y)); _, f1, k1 = best(allidx, g, h)
        if f1 is None: break
        left = allidx[Bn[:, f1] <= k1]; right = allidx[Bn[:, f1] > k1]; node = [f1, float(th[f1][k1])]; vals = []
        for side in (left, right):
            _, f2, k2 = best(side, g, h)
            if f2 is None: f2, k2 = 0, 0
            t2 = float(th[f2][k2]) if len(th[f2]) else 0.0
            node += [f2, t2]
            for sub in (side[Bn[side, f2] <= k2], side[Bn[side, f2] > k2]):
                v = float(-g[sub].sum() / (h[sub].sum() + lam)) if len(sub) else 0.0; vals.append(v); F[sub] += lr * v
        trees.append(node[:2] + node[2:4] + node[4:6] + [vals])
    return dict(type='gbm', feat=B.FEAT, base=base, lr=lr, trees=[[int(t[0]), t[1], int(t[2]), t[3], int(t[4]), t[5], t[6]] for t in trees])


def predict(M, X):
    if M['type'] == 'logit':
        z = ((X - np.array(M['mu'])) / np.array(M['sd'])) @ np.array(M['w']) + M['b']
    else:
        z = np.full(len(X), M['base'])
        for (f1, t1, f2l, t2l, f2r, t2r, v) in M['trees']:
            l = X[:, f1] <= t1; ll = X[:, f2l] <= t2l; rl = X[:, f2r] <= t2r
            z += M['lr'] * np.where(l, np.where(ll, v[0], v[1]), np.where(rl, v[2], v[3]))
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


# ------------------------------------------------------------------ gate proxy
def gate(S, p, thr):
    """reported trk mask under the gate (exact output proxy): first age with p >= thr (<= A), else never"""
    rep = S['trk'].copy(); first = {}
    for l, a, q in zip(S['id'], S['age'], p):
        l = int(l)
        if l not in first and a <= A and q >= thr: first[l] = a
    nb = nrb = nwb = 0
    for l, f in S['locks'].items():
        logged = (S['id'] == l).any()
        if not logged: continue
        r = first.get(l, None); right = S['on'][f].sum() >= (~S['on'][f]).sum(); nb += 1
        if r is None: rep[f] = False
        else:
            rep[f[:r]] = False; nrb += 1; nwb += not right
    return rep, (nb, nrb, nwb)


def metr(S, rep):
    trk = S['trk'] & rep; on = S['on'] & rep
    return dict(kept3=100 * on[S['k3']].mean(), fk=100 * on[S['fk']].mean(), fk2=100 * on[S['fk2']].mean(),
                aw=100 * (trk & ~on).sum() / max(trk.sum(), 1), vw=100 * (trk & S['vis'] & ~on).sum() / max((trk & S['vis']).sum(), 1),
                trkp=100 * trk.mean(), W=int((trk & ~on).sum()), T=int(trk.sum()), ON=int(on.sum()),
                c=(int(on[S['k3']].sum()), int(S['k3'].sum()), int(on[S['fk']].sum()), int(S['fk'].sum())))


def table(SS, P, thrs, lines, title):
    base = {S['tag']: metr(S, np.ones_like(S['trk'])) for S in SS}
    rng = np.random.default_rng(0); res = []
    lines.append(f'\n### {title}\n| thr | AW/trk rec-mean diff [CI] | fk diff [CI] | kept3 diff [CI] | vw diff | trk % diff | pooled AW/trk | W removed % | on kept % | births reported / wrong reported |'
                 '\n|---|---|---|---|---|---|---|---|---|---|')
    W0 = sum(base[t]['W'] for t in base); T0 = sum(base[t]['T'] for t in base); O0 = sum(base[t]['ON'] for t in base)
    lines.append(f'| base | AW {np.mean([base[t]["aw"] for t in base]):.1f} | fk {np.mean([base[t]["fk"] for t in base]):.1f} | kept3 {np.mean([base[t]["kept3"] for t in base]):.1f} | vw {np.mean([base[t]["vw"] for t in base]):.1f} | {np.mean([base[t]["trkp"] for t in base]):.1f} | {100*W0/T0:.1f} | 0 | 100 | |')
    for thr in thrs:
        M = {}; bc = [0, 0, 0]
        for S, p in zip(SS, P):
            rep, b = gate(S, p, thr); M[S['tag']] = metr(S, rep); bc = [x + y for x, y in zip(bc, b)]
        cells = {}
        for k in ('aw', 'fk', 'kept3', 'vw', 'trkp'):
            d = np.array([M[t][k] - base[t][k] for t in M]); bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
            cells[k] = (d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5))
        W = sum(M[t]['W'] for t in M); T = sum(M[t]['T'] for t in M); ON = sum(M[t]['ON'] for t in M)
        r = dict(thr=thr, **{k: cells[k] for k in cells}, pooled_aw=100 * W / max(T, 1), wrem=100 * (1 - W / W0), onkept=100 * ON / O0, births=bc)
        res.append(r)
        f = lambda k: f'{cells[k][0]:+.2f} [{cells[k][1]:+.2f},{cells[k][2]:+.2f}]'
        lines.append(f'| {thr:.3f} | {f("aw")} | {f("fk")} | {f("kept3")} | {cells["vw"][0]:+.2f} | {cells["trkp"][0]:+.2f} | {r["pooled_aw"]:.1f} | {r["wrem"]:.1f} | {r["onkept"]:.1f} | {bc[1]}/{bc[0]} , {bc[2]} |')
    return res


def main_fit():
    SS = [load(t) for t in tags('new')]; lines = ['# T40 fit (new twin 12, LORO)']
    for S in SS: lines.append(f'- {S["tag"]}: samples {len(S["id"])}, locks logged {len(set(S["id"].tolist()))}, tracked {int(S["trk"].sum())}')
    P = {'L': [], 'G': []}
    for k in range(len(SS)):
        tr = [S for j, S in enumerate(SS) if j != k]
        X = np.concatenate([S['x'] for S in tr]); wp = np.concatenate([S['wp'] for S in tr]); wn = np.concatenate([S['wn'] for S in tr])
        P['L'].append(predict(fit_logit(X, wp, wn), SS[k]['x'])); P['G'].append(predict(fit_gbm(X, wp, wn), SS[k]['x']))
        print('loro', SS[k]['tag'], flush=True)
    au = {}
    for m in ('L', 'G'):
        s = np.concatenate(P[m]); wp = np.concatenate([S['wp'] for S in SS]); wn = np.concatenate([S['wn'] for S in SS]); a0 = np.concatenate([S['age'] == 0 for S in SS])
        bl = np.concatenate([np.full(len(S['id']), 1.0) for S in SS])
        # birth level (age 0, unweighted births: right = on >= W over the life)
        yb = np.concatenate([[S['on'][S['locks'][int(l)]].sum() >= (~S['on'][S['locks'][int(l)]]).sum() for l in S['id']] for S in SS]).astype(float)
        au[m] = dict(pooled=auc_w(s, wp, wn), age0=auc_w(s[a0], wp[a0], wn[a0]), birth=auc_w(s[a0], yb[a0], 1 - yb[a0]),
                     age5=auc_w(s[np.concatenate([S['age'] == 5 for S in SS])], wp[np.concatenate([S['age'] == 5 for S in SS])], wn[np.concatenate([S['age'] == 5 for S in SS])]),
                     age15=auc_w(s[np.concatenate([S['age'] == 15 for S in SS])], wp[np.concatenate([S['age'] == 15 for S in SS])], wn[np.concatenate([S['age'] == 15 for S in SS])]))
        lines.append(f'- LORO AUC {m}: frame-weighted pooled ages {au[m]["pooled"]:.3f}, age 0 {au[m]["age0"]:.3f}, age 5 {au[m]["age5"]:.3f}, age 15 {au[m]["age15"]:.3f}; birth-count (right = on >= W) age 0 {au[m]["birth"]:.3f}')
    # single-feature AUCs (pooled ages, frame-weighted) for reading
    X = np.concatenate([S['x'] for S in SS]); wp = np.concatenate([S['wp'] for S in SS]); wn = np.concatenate([S['wn'] for S in SS])
    lines.append('- single-feature AUC (pooled ages, frame-weighted, right > wrong): ' + ', '.join(f'{f} {auc_w(X[:, j], wp, wn):.2f}' for j, f in enumerate(B.FEAT)))
    pick = 'G' if (au['G']['pooled'] >= au['L']['pooled'] + 0.02 and au['G']['age0'] >= au['L']['age0'] + 0.02) else 'L'
    lines.append(f'- model rule (G only if +0.02 on pooled and age-0 AUC): **{pick}**')
    thrs = np.round(np.arange(0.05, 0.951, 0.025), 3)
    res = table(SS, P[pick], thrs, lines, f'LORO gate proxy, model {pick}, new 12 (exact output proxy; base = c3m3)')
    ok = [r for r in res if r['fk'][0] >= -2.5 and r['kept3'][0] >= -3.0]
    sel = min(ok, key=lambda r: r['aw'][0]) if ok else max(res, key=lambda r: r['fk'][0])
    lines.append(f'\n- threshold rule (lowest AW with fk >= -2.5 and kept3 >= -3; else smallest fk loss): **thr {sel["thr"]:.3f}** '
                 f'(AW {sel["aw"][0]:+.2f}, fk {sel["fk"][0]:+.2f}, kept3 {sel["kept3"][0]:+.2f}; {"qualified" if ok else "NONE qualified"})')
    # oracle bound: hide every born-wrong lock (on < W over life), report right ones at age 0
    OR = []
    for S in SS:
        rep = S['trk'].copy()
        for l, f in S['locks'].items():
            if S['on'][f].sum() < (~S['on'][f]).sum(): rep[f] = False
        OR.append(metr(S, rep))
    lines.append(f'- oracle (hide every lock with on < W over its life, no delay): rec-mean AW/trk {np.mean([o["aw"] for o in OR]):.1f}, pooled '
                 f'{100*sum(o["W"] for o in OR)/sum(o["T"] for o in OR):.1f}, fk {np.mean([o["fk"] for o in OR]):.1f}')
    full = {}
    X = np.concatenate([S['x'] for S in SS]); wp = np.concatenate([S['wp'] for S in SS]); wn = np.concatenate([S['wn'] for S in SS])
    for m, fn in (('L', fit_logit), ('G', fit_gbm)):
        full[m] = fn(X, wp, wn); json.dump(full[m], open(f'{O}/model_{m}.json', 'w'))
    Lm = full['L']; lines.append('- deployed L weights (standardized): ' + ', '.join(f'{f} {w:+.2f}' for f, w in zip(B.FEAT, Lm['w'])) + f', bias {Lm["b"]:+.2f}')
    open(f'{O}/select.txt', 'w').write(f'{pick} {sel["thr"]:.3f}\n')
    np.savez(f'{O}/loro40.npz', **{f'{m}_{S["tag"]}': p for m in P for S, p in zip(SS, P[m])})
    open(f'{O}/fit40.md', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))


def main_proxy(setname, model, thr):
    M = json.load(open(model)); SS = [load(t) for t in tags(setname)]; lines = []
    thrs = sorted(set([thr] + list(np.round(np.arange(0.05, 0.951, 0.05), 3))))
    table(SS, [predict(M, S['x']) for S in SS], thrs, lines, f'deployed {os.path.basename(model)} proxy on {setname} 12 (selected thr {thr})')
    open(f'{O}/proxy40_{setname}.md', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    if sys.argv[1] == 'fit': main_fit()
    else: main_proxy(sys.argv[2], sys.argv[3], float(sys.argv[4]))
