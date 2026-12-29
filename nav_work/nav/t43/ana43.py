"""t43/ana43.py: step 1 measurement on EMO=log replays (rows == c3c): per birth right / wrong, colour-edge evidence at ages, cannot-tell
reasons, and output-proxy cost curves of (1) birth verification, (3) lock-life end, both; by birth turn band.
Usage: ana43.py SET(new|old) [SUF=log]   -> prints markdown; json res/meas43_SET.json
Frame verdict (from the per-lag tuples of emo43, fields LOGF): see verdict(). Proxy = output only (a rejected / ended lock is hidden; in a
real replay the tracker also drops it and bans the spot, which can change later locks)."""
import sys, json, os, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t36'); import fair36 as F36
F = dict(Wm=0, Ws=1, Wwide=2, Wom=3, Wos=4, nm=5, ns=6, cs=7, ca=8, tm=9, nbg=10, ngood=11, wid=12)
FPS = 15.0


def tags(s):
    pre = 't9' if s == 'old' else 't9n'
    return [f'{pre}{a}_l_s{x}' for a in ('b', 'f1', 'f2', 'f12') for x in (37, 39, 42)]


def rate(tag, n):
    R = np.load(f'{N}/t19/res/rs_{tag}.npz')['Rt_cv'][:n]; t = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['sim_t'][:n]
    a = np.zeros(n)
    for i in range(1, n): a[i] = np.degrees(np.arccos(np.clip((np.trace(R[i].T @ R[i - 1]) - 1) / 2, -1, 1)))
    r = a / np.maximum(np.r_[1 / 15, np.diff(t)], 1e-3); return np.convolve(r, np.ones(5) / 5, 'same')


sys.path.insert(0, f'{N}/t43'); import gate43
P0 = gate43.P_DEF; verdict = gate43.verdict


def load(tag, suf='log', p=P0):
    sc = np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v38.npz'); trk, on, vis = sc['trk'].astype(bool), sc['on'].astype(bool), sc['vis'].astype(bool)
    n = len(trk); sp = np.load(f'{N}/t19/truth/{tag}.truth19.npz')['speed'][:n]; k3, fk, fk2, mov = F36.masks(vis, sp)
    E = {}
    for l in open(f'{N}/t43/out/{tag}.emo_{suf}.jsonl'):
        r = json.loads(l); E[r['i']] = r
    rows = [json.loads(l) for l in open(f'{N}/t43/out/{tag}.trk_rp_{suf}.jsonl')][:n]
    ids = np.full(n, -1); kind = {}
    for i, r in enumerate(rows):
        if r['st'] == 'track':
            ids[i] = r['id']
            if r['id'] not in kind:
                tr = r.get('tr'); kind[r['id']] = tr[3] if isinstance(tr, list) and len(tr) > 3 and isinstance(tr[3], str) else 'net'
    assert (ids >= 0).sum() == trk.sum(), (tag, (ids >= 0).sum(), trk.sum())
    V = np.zeros(n, np.int8); why = np.array([''] * n, dtype=object)   # 1 move, -1 still, 0 cannot tell
    for i in np.nonzero(trk)[0]:
        r = E.get(int(i))
        if r is None: why[i] = 'nolog'; continue
        v, w = verdict(r, p); V[i] = 1 if v == 'move' else (-1 if v == 'still' else 0); why[i] = w or ''
    L = {}
    for i in np.nonzero(ids >= 0)[0]: L.setdefault(int(ids[i]), []).append(int(i))
    return dict(tag=tag, n=n, trk=trk, on=on, vis=vis, k3=k3, fk=fk, V=V, why=why, locks={l: np.array(f) for l, f in L.items()}, kind=kind,
                rate=rate(tag, n), ms=np.array([E[i]['ms'] for i in E]))


def policy(S, B=None, T=None, KM=1, NSB=2, NST=5, pend='strict'):
    """output proxy -> reported mask. B: birth window (frames) or None; T: lock-life (frames) or None.
    (1) pending from birth until KM move frames (reported from then); at age B: still-leaning (>= NSB still frames, no move) -> rejected
        (hidden for life); else cannot tell -> reported. pend='strict': hidden while pending; 'lean': hidden only while still-leaning.
    (3) reported lock with < KM move frames since birth and >= NST still frames by age T -> ended (hidden from T on; real replay: dropped)."""
    rep = S['trk'].copy(); st = {'rej': 0, 'end': 0, 'ver': 0, 'unk': 0}
    for l, f in S['locks'].items():
        v = S['V'][f]; cm = np.cumsum(v == 1); cs_ = np.cumsum(v == -1)
        if B is not None:
            ver = np.nonzero(cm >= KM)[0]; a_ver = int(ver[0]) if len(ver) else None
            if a_ver is not None and a_ver <= B:
                if pend == 'strict': rep[f[:a_ver]] = False
                else: rep[f[:a_ver][(cs_[:a_ver] >= NSB)]] = False
                st['ver'] += 1
            else:
                a_end = min(B, len(f) - 1)
                lean = cs_[a_end] >= NSB and cm[a_end] < KM
                if lean and len(f) > B: rep[f] = False; st['rej'] += 1; continue
                if lean and len(f) <= B: rep[f] = False; st['rej'] += 1; continue   # died while pending, never verified
                if pend == 'strict': rep[f[:B + 1]] = False
                else: rep[f[:B + 1][(cs_[:B + 1] >= NSB) & (cm[:B + 1] < KM)]] = False
                st['unk'] += 1
        if T is not None and len(f) > T:
            if cm[T] < KM and cs_[T] >= NST: rep[f[T:]] = False; st['end'] += 1
    return rep, st


def metr(SS, reps):
    T = W = Tb = 0; on_ = fk_ = fkon = 0; base = dict(T=0, W=0, fkon=0)
    for S, rep in zip(SS, reps):
        trk = S['trk'] & rep; on = S['on'] & rep
        T += trk.sum(); W += (trk & ~S['on']).sum(); fk_ += S['fk'].sum(); fkon += (on & S['fk']).sum()
        base['T'] += S['trk'].sum(); base['W'] += (S['trk'] & ~S['on']).sum(); base['fkon'] += (S['on'] & S['fk']).sum()
    aw = 100 * W / max(T, 1); aw0 = 100 * base['W'] / max(base['T'], 1)
    return dict(aw=aw, aw0=aw0, Wcut=100 * (1 - W / max(base['W'], 1)), Wrm=int(base['W'] - W), onrm=int(base['T'] - base['W'] - (T - W)),
                fklost=int(base['fkon'] - fkon), fk=100 * fkon / max(fk_, 1), fk0=100 * base['fkon'] / max(fk_, 1))


def recmean(SS, reps, rng):
    """rec-mean AW / fk diffs with bootstrap CI"""
    d_aw = []; d_fk = []
    for S, rep in zip(SS, reps):
        trk = S['trk'] & rep; on = S['on'] & rep
        d_aw.append(100 * (trk & ~S['on']).sum() / max(trk.sum(), 1) - 100 * (S['trk'] & ~S['on']).sum() / max(S['trk'].sum(), 1))
        d_fk.append(100 * (on & S['fk']).sum() / max(S['fk'].sum(), 1) - 100 * (S['on'] & S['fk']).sum() / max(S['fk'].sum(), 1))
    out = {}
    for k, d in (('aw', np.array(d_aw)), ('fk', np.array(d_fk))):
        bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]; out[k] = (float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    return out


def main():
    s = sys.argv[1] if len(sys.argv) > 1 else 'new'; suf = sys.argv[2] if len(sys.argv) > 2 else 'log'
    SS = [load(t, suf) for t in tags(s)]; out = []; J = {}
    pr = lambda x: out.append(x)
    ms = np.concatenate([S['ms'] for S in SS])
    pr(f'# T43 step 1 measurement, twin {s} 12 (rows = c3c), params {P0}\n\nEvidence cost (Mac, background QoS, per tracked frame, full test every frame): mean {ms.mean():.1f} ms, p95 {np.percentile(ms, 95):.1f}\n')
    # ---- per birth table
    ages = (0, 5, 8, 15)
    rows = []
    for S in SS:
        for l, f in S['locks'].items():
            on = S['on'][f]; v = S['V'][f]; right = on.sum() > (~on).sum()
            br = S['rate'][f[0]]; band = '<30' if br < 30 else ('30-60' if br < 60 else '>=60')
            e = [bool((v[:a + 1] == 1).any()) for a in ages]; sti = [int((v[:a + 1] == -1).sum()) for a in ages]
            w = [S['why'][i] for i in f[:16] if v[f.tolist().index(i)] == 0] if False else [S['why'][i] for k, i in enumerate(f[:16]) if v[k] == 0]
            rows.append(dict(tag=S['tag'], id=l, right=bool(right), kind=S['kind'][l], band=band, n=len(f), on=int(on.sum()), W=int((~on).sum()), ev=e, st=sti,
                             why=w, nv=int((v[:16] != 0).sum())))
    pr('## Births: share with move evidence by age (any move frame in ages 0..a), still frames, frame-weighted\n')
    pr('| group | births | frames on / W | move@0 | move@0.33s | move@0.5s | move@1s | >=2 still@1s & no move | cannot-tell frames (first 1 s) |\n|---|---|---|---|---|---|---|---|---|')
    def grp(sel, name):
        R = [r for r in rows if sel(r)]
        if not R: return
        n = len(R); e = np.array([r['ev'] for r in R]); stl = np.array([(r['st'][3] >= 2 and not r['ev'][3]) for r in R])
        wt = np.array([r['on'] + r['W'] for r in R], float)
        nct = sum(len(r['why']) for r in R); nfr = sum(min(16, r['n']) for r in R)
        pr(f"| {name} | {n} | {sum(r['on'] for r in R)} / {sum(r['W'] for r in R)} | " + ' | '.join(f"{100 * e[:, k].mean():.0f}% ({100 * (wt * e[:, k]).sum() / wt.sum():.0f}%)" for k in range(4))
           + f" | {100 * stl.mean():.0f}% ({100 * (wt * stl).sum() / wt.sum():.0f}%) | {100 * nct / max(nfr, 1):.0f}% |")
    for band in ('all', '<30', '30-60', '>=60'):
        for rr, nm in ((True, 'right'), (False, 'wrong')):
            grp(lambda r: r['right'] == rr and (band == 'all' or r['band'] == band), f'{nm} {band}')
    for k in ('net', 'chain', 'mem'):
        for rr, nm in ((True, 'right'), (False, 'wrong')):
            grp(lambda r: r['right'] == rr and r['kind'] == k, f'{nm} route {k}')
    # ---- cannot-tell reasons (all tracked frames, split on / W)
    pr('\n## Frame verdicts on all tracked frames (share of on frames | of W frames) and cannot-tell reasons\n')
    tot = {}
    for S in SS:
        f = S['trk']
        for lab, m in (('on', f & S['on']), ('W', f & ~S['on'])):
            for i in np.nonzero(m)[0]:
                k = {1: 'move', -1: 'still'}.get(int(S['V'][i]), 'ct:' + S['why'][i]); tot.setdefault(lab, {}); tot[lab][k] = tot[lab].get(k, 0) + 1
    keys = sorted(set(tot['on']) | set(tot['W']))
    pr('| verdict | on | W |\n|---|---|---|')
    for k in keys: pr(f"| {k} | {100 * tot['on'].get(k, 0) / sum(tot['on'].values()):.1f} | {100 * tot['W'].get(k, 0) / sum(tot['W'].values()):.1f} |")
    for band, lo, hi in (('<30', 0, 30), ('30-60', 30, 60), ('>=60', 60, 1e9)):
        c = {'on': [0, 0, 0], 'W': [0, 0, 0]}
        for S in SS:
            for lab, m in (('on', S['trk'] & S['on']), ('W', S['trk'] & ~S['on'])):
                m = m & (S['rate'] >= lo) & (S['rate'] < hi); v = S['V'][m]
                c[lab][0] += (v == 1).sum(); c[lab][1] += (v == -1).sum(); c[lab][2] += (v == 0).sum()
        f = lambda a: '/'.join(f'{100 * x / max(sum(a), 1):.0f}' for x in a)
        pr(f"| frames turn {band}: move/still/ct | {f(c['on'])} | {f(c['W'])} |")
    # ---- cost curves
    pr('\n## Cost curves (output proxy; pooled): W removed % | right (on) frames lost | fk frames lost | pooled AW/trk | pooled fk | rec-mean AW / fk diff [CI]\n')
    pr('| arm | births ver/unk/rej/end | W cut % | on lost | fk lost | AW/trk | fk | rec AW diff | rec fk diff |\n|---|---|---|---|---|---|---|---|---|')
    rng = np.random.default_rng(0)
    arms = [('base', {})]
    for B in (5, 8, 15):
        for KM in (1, 2):
            for pend in ('strict', 'lean'):
                arms.append((f'(1) B{B} KM{KM} {pend}', dict(B=B, KM=KM, pend=pend)))
    for T in (15, 30, 45, 75):
        for NST in (3, 5, 10):
            arms.append((f'(3) T{T} NST{NST}', dict(T=T, NST=NST)))
    for B in (8, 15):
        for T in (30, 45):
            arms.append((f'(1+3) B{B} lean T{T} NST5', dict(B=B, KM=1, pend='lean', T=T, NST=5)))
            arms.append((f'(1+3) B{B} strict T{T} NST5', dict(B=B, KM=1, pend='strict', T=T, NST=5)))
    for name, kw in arms:
        R = [policy(S, **kw) for S in SS]; reps = [r[0] for r in R]; stt = {k: sum(r[1][k] for r in R) for k in R[0][1]}
        m = metr(SS, reps); rm = recmean(SS, reps, rng)
        pr(f"| {name} | {stt['ver']}/{stt['unk']}/{stt['rej']}/{stt['end']} | {m['Wcut']:.1f} | {m['onrm']} | {m['fklost']} | {m['aw0']:.1f}->{m['aw']:.1f} | {m['fk0']:.1f}->{m['fk']:.1f} | "
           f"{rm['aw'][0]:+.2f} [{rm['aw'][1]:+.2f},{rm['aw'][2]:+.2f}] | {rm['fk'][0]:+.2f} [{rm['fk'][1]:+.2f},{rm['fk'][2]:+.2f}] |")
        J[name] = dict(m=m, rm=rm, st=stt)
        if name != 'base' and name in ('(1) B15 KM1 lean', '(3) T45 NST5', '(1+3) B15 lean T45 NST5', '(1) B8 KM1 lean', '(1+3) B8 lean T30 NST5'):
            cells = []
            for band, lo, hi in (('<30', 0, 30), ('30-60', 30, 60), ('>=60', 60, 1e9)):
                Wr = onr = fkr = W0 = 0
                for S, rep in zip(SS, reps):
                    bm = (S['rate'] >= lo) & (S['rate'] < hi); lost = S['trk'] & ~rep & bm
                    Wr += (lost & ~S['on']).sum(); onr += (lost & S['on']).sum(); fkr += (lost & S['on'] & S['fk']).sum(); W0 += (S['trk'] & ~S['on'] & bm).sum()
                cells.append(f'{band}: W -{100 * Wr / max(W0, 1):.0f}% ({Wr}) on -{onr} fk -{fkr}')
            pr(f'|  by frame turn band | ' + ' ; '.join(cells) + ' | | | | | | | |')
    print('\n'.join(out)); json.dump(J, open(f'{N}/t43/res/meas43_{s}.json', 'w'), indent=0, default=float)
    open(f'{N}/t43/res/meas43_{s}.md', 'w').write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
