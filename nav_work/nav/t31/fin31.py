"""t31/fin31.py BASE ARM SETTING [--twin TBASE TARM]: per-domain table of a tracker change on the vision-sim domains (t31/sc/*_{BASE|ARM}.json),
paired sequence bootstrap 95 % CI (4000 resamples, seed 0) of the difference ARM - BASE for kept3, kept, AW/trk, vw (all frame-pooled ratios
within the resample), memory-relock wrong-born frames (memW), n better/worse sequences (kept3). Domains: simrec, simreal, photo, style, t13c, ALL.
--twin TBASE TARM: also the 12 twin tuning recordings from fin29.load (t29/sc ... t19/truth), recording bootstrap, same columns (twin kept3 /
kept are per-recording means as in fin29; AW/trk per-recording mean).
Judgement helper (T31a rule): per domain flag LOSS if kept3 CI lower <= -2 or AW/trk CI upper >= +2."""
import sys, json, glob, os, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31'); import sim31
T31 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31'
DOMS = ['simrec', 'simreal', 'photo', 'style', 't13c']


def load(arm, st, dom):
    R = {}
    for q in sim31.seqs(dom):
        f = f"{T31}/sc/{q.replace('/', '__')}_{st}_{arm}.json"
        if os.path.exists(f): R[q] = json.load(open(f))
    return R


def stats(rs):
    s = lambda k: sum(r[k] for r in rs)
    memW = sum(r['births'].get('mem', {}).get('W', 0) for r in rs)
    return dict(kept3=100 * s('onvis3') / max(s('vis3'), 1), kept=100 * s('onvis') / max(s('vis'), 1), aw=100 * s('aw') / max(s('trk'), 1),
                vw=100 * s('vw') / max(s('tv'), 1), memW=memW, trk=100 * s('trk') / max(s('n'), 1), ms=float(np.mean([r['ms_trk_per_frame'] for r in rs])))


def arrays(R, keys):
    return {k: np.array([R[q][k] for q in keys], float) for k in ('onvis3', 'vis3', 'onvis', 'vis', 'aw', 'trk', 'vw', 'tv')}


def boot(B, A, keys, nb=4000):
    rng = np.random.default_rng(0); n = len(keys); I = rng.integers(0, n, (nb, n))
    a, b = arrays(A, keys), arrays(B, keys); out = {}
    for name, num, den in (('kept3', 'onvis3', 'vis3'), ('kept', 'onvis', 'vis'), ('aw', 'aw', 'trk'), ('vw', 'vw', 'tv')):
        f = lambda X, idx: 100 * X[num][idx].sum(-1) / np.maximum(X[den][idx].sum(-1), 1)
        d0 = float(f(a, np.arange(n)) - f(b, np.arange(n))); d = f(a, I) - f(b, I)
        out[name] = (d0, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
    k3 = lambda X: 100 * X['onvis3'] / np.maximum(X['vis3'], 1)
    m = b['vis3'] > 0; dd = (k3(a) - k3(b))[m]
    out['k3_better'] = (int((dd > 0.5).sum()), int((dd < -0.5).sum()), int(m.sum()))
    return out


def row(name, B, A, keys):
    sb, sa = stats([B[q] for q in keys]), stats([A[q] for q in keys]); c = boot(B, A, keys)
    flag = 'LOSS' if (c['kept3'][1] <= -2 or c['aw'][2] >= 2) else 'ok'
    f = lambda k: f"{c[k][0]:+5.2f} [{c[k][1]:+5.2f},{c[k][2]:+5.2f}]"
    return (f"| {name} | {len(keys)} | {sb['kept3']:.1f}/{sa['kept3']:.1f} | {f('kept3')} | {sb['kept']:.1f}/{sa['kept']:.1f} | {f('kept')} | "
            f"{sb['aw']:.1f}/{sa['aw']:.1f} | {f('aw')} | {sb['vw']:.1f}/{sa['vw']:.1f} | {f('vw')} | {sb['memW']}/{sa['memW']} | "
            f"{c['k3_better'][0]}/{c['k3_better'][1]} of {c['k3_better'][2]} | {sb['ms']:.2f}/{sa['ms']:.2f} | {flag} |"), c


def twin(tb, ta):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29'); import fin29
    B, A = fin29.load(tb), fin29.load(ta); rng = np.random.default_rng(0); out = {}
    for k in ('kept3', 'kept', 'aw', 'vw'):
        pb, pa = fin29.per(B, k), fin29.per(A, k); d = np.array([pa[t] - pb[t] for t in B])
        bs = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        out[k] = (float(np.mean(list(pb.values()))), float(np.mean(list(pa.values()))), float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    f = lambda k: f"{out[k][0]:.1f}/{out[k][1]:.1f} | {out[k][2]:+5.2f} [{out[k][3]:+5.2f},{out[k][4]:+5.2f}]"
    flag = 'LOSS' if (out['kept3'][3] <= -2 or out['aw'][4] >= 2) else 'ok'
    return f"| twin12 ({tb}->{ta}) | 12 | {f('kept3')} | {f('kept')} | {f('aw')} | {f('vw')} | - | - | - | {flag} |"


if __name__ == '__main__':
    b, a, st = sys.argv[1:4]
    print(f"### {a} vs {b}, step setting {st} (cells: base/arm, diff [95% CI])")
    print('| domain | n | kept3 | d kept3 | kept | d kept | AW/trk | d AW/trk | vw | d vw | memW | kept3 seq +/- | ms/fr trk | flag |')
    print('|' + '---|' * 14)
    allk = []; BA = {}; AA = {}; res = {}
    for d in DOMS:
        B, A = load(b, st, d), load(a, st, d); keys = [q for q in B if q in A]
        if not keys: continue
        line, c = row(d, B, A, keys); print(line); res[d] = c
        allk += keys; BA.update(B); AA.update(A)
    if allk:
        line, c = row('ALL sim', BA, AA, allk); print(line); res['ALL'] = c
    if '--twin' in sys.argv:
        i = sys.argv.index('--twin'); print(twin(sys.argv[i + 1], sys.argv[i + 2]))
    json.dump(res, open(f'{T31}/res/fin31_{b}_{a}_{st}.json', 'w'), indent=1)


# ---- behaviour proxies (user addition 2026-12-15): closed-loop risk flags, from the per-frame arrays
def proxies(z, fps):
    """trk %, time to first lock (any lock / on-target lock) from the first visible frame, relock time after each loss
    (a lock ends: track -> not track) to the next lock (sequence end without relock = censored, counted separately)."""
    trk, vis, on = z['trk'], z['vis'], z['on']; n = len(trk)
    fv = np.nonzero(vis)[0]; r = dict(n=n, trk=int(trk.sum()), first=None, first_on=None, relock=[], cens=0)
    if len(fv):
        a = fv[0]; k = np.nonzero(trk[a:])[0]; k2 = np.nonzero((trk & on)[a:])[0]
        r['first'] = k[0] / fps if len(k) else None; r['first_on'] = k2[0] / fps if len(k2) else None
        r['nofirst'] = int(not len(k))
    for i in range(1, n):
        if trk[i - 1] and not trk[i]:
            k = np.nonzero(trk[i:])[0]
            if len(k): r['relock'].append(k[0] / fps)
            else: r['cens'] += 1
    return r


def ptab(P):
    q = lambda x, p: f"{np.percentile(x, p):.2f}" if len(x) else '-'
    fl = [r['first'] for r in P if r['first'] is not None]; fo = [r['first_on'] for r in P if r['first_on'] is not None]
    rl = sum((r['relock'] for r in P), [])
    return (f"{100 * sum(r['trk'] for r in P) / max(sum(r['n'] for r in P), 1):.1f} | {q(fl, 50)}/{q(fl, 90)} (none {sum(r.get('nofirst', 0) for r in P)}) | "
            f"{q(fo, 50)}/{q(fo, 90)} | {q(rl, 50)}/{q(rl, 90)} (n {len(rl)}, cens {sum(r['cens'] for r in P)})")


def sim_proxies(arm, st, dom):
    P = []
    for q in sim31.seqs(dom):
        f = f"{T31}/sc/{q.replace('/', '__')}_{st}_{arm}.npz"
        if os.path.exists(f): P.append(proxies(np.load(f), sim31.fps_of(q)))
    return P


def twin_proxies(arm):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t18')
    import fin29, m17
    P = []
    for t in m17.RECS:
        for d in fin29.D:
            f = f'{fin29.N}/{d}/frames_{t}_rp_{arm}_v19.npz'
            if os.path.exists(f):
                sim_t = np.load(f'{fin29.N}/t19/truth/{t}.truth19.npz')['sim_t']; fps = 1 / np.median(np.diff(sim_t))
                P.append(proxies(np.load(f), fps)); break
    return P


def proxy_table(b, a, st, tw=None):
    print(f"\n### behaviour proxies (offline), step {st}: tracking % | first lock s med/p90 (from first visible frame; none = never locked) | "
          f"first ON-target lock s med/p90 | relock after a loss s med/p90 (n losses relocked, cens = never relocked)")
    print('| domain | arm | trk % | first lock | first on-target | relock |'); print('|---|---|---|---|---|---|')
    allP = {b: [], a: []}
    for d in DOMS:
        for arm in (b, a):
            P = sim_proxies(arm, st, d)
            if P: print(f'| {d} | {arm} | {ptab(P)} |'); allP[arm] += P
    for arm in (b, a):
        if allP[arm]: print(f'| ALL sim | {arm} | {ptab(allP[arm])} |')
    if tw:
        for arm in tw:
            P = twin_proxies(arm)
            if P: print(f'| twin12 | {arm} | {ptab(P)} |')


if __name__ == '__main__':
    tw = None
    if '--twin' in sys.argv: i = sys.argv.index('--twin'); tw = sys.argv[i + 1:i + 3]
    proxy_table(sys.argv[1], sys.argv[2], sys.argv[3], tw)
