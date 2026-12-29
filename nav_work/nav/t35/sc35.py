"""t35/sc35.py = t34/sc34.py reading t35/out, writing t35/sc."""
"""t34/sc34.py = t31b/sc31b.py reading t34/out, writing t34/sc; imports t34/sim34 (long domain). t31b/sc31b.py = t31/sc31.py reading t31b/out, writing t31b/sc (sim31 / seg from t31).
t31/sc31.py SEQ SETTING SUF: score one sim replay (out/<tag>.trk_SUF.jsonl) against sim truth (sim31.truth), twin v19 semantics:
vis = mover px >= 40 and not unknown; on = track and a mover pixel within 25 px of the point (hidden: inside the hidden-extent bbox + 10 px);
unknown frames (t13c stopped movers) are not scored at all. Writes sc/<tag>_SUF.json: per-sequence counts (n, trk, tv, vw, aw, vis, onvis,
vis3, onvis3, memW = wrong-born SHOLD-memory relock frames, memN, chainW, netW) - fin31.py pools / bootstraps them."""
import sys, json, os, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31'); import sim31; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'); import sim34  # noqa
T31 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t35'
VIS_PX = 40; NEAR = 25; PAD = 10


def score(seq, setting, suf, Z=None):
    tag = seq.replace('/', '__') + '_' + setting
    rows = [json.loads(l) for l in open(f'{T31}/out/{tag}.trk_{suf}.jsonl')]
    Z = Z or sim31.truth(seq); n = len(rows); assert n == Z['n'], (n, Z['n'])
    mv = Z['mv']; npx = mv.reshape(n, -1).sum(1); unk = Z['unk']
    trk = np.array([r['st'] == 'track' for r in rows]) & ~unk
    u = np.array([r['u'] if r['u'] is not None else np.nan for r in rows], float); v = np.array([r['v'] if r['v'] is not None else np.nan for r in rows], float)
    vis = (npx >= VIS_PX) & ~unk
    on = np.zeros(n, bool)
    for i in np.nonzero(trk)[0]:
        if not (np.isfinite(u[i]) and np.isfinite(v[i])): continue
        if npx[i] > 0:
            x0, x1 = int(max(0, u[i] - NEAR)), int(min(360, u[i] + NEAR + 1)); y0, y1 = int(max(0, v[i] - NEAR)), int(min(640, v[i] + NEAR + 1))
            on[i] = x1 > x0 and y1 > y0 and mv[i, y0:y1, x0:x1].any()
        else:
            e = Z['ext'][i]
            on[i] = bool(np.all(np.isfinite(e)) and e[0] - PAD <= u[i] <= e[2] + PAD and e[1] - PAD <= v[i] <= e[3] + PAD)
    v3 = vis & (Z['still_s'] < 3.0)
    # births (t27/seg27 logic): new lock path segments, kind by path prefix / trust tag; W = wrong frames of wrong-born segments
    kinds = {}; prevp = ''; prevst = ''; i = 0
    while i < n:
        r = rows[i]
        if r['st'] == 'track' and not (isinstance(r['tr'], list) and r['tr'] and r['tr'][-1] == 'hold') and (prevst != 'track' or r['path'] != prevp):
            p = r['path']; pre = p.split('@')[0] if '@' in p else 'net'; kind = pre
            if pre == 'mem':
                t = r['tr']; kind = t[-1] if (isinstance(t, list) and t and t[-1] in ('mem', 'chain')) else 'mem?'
            j = i
            while j + 1 < n and rows[j + 1]['st'] == 'track' and rows[j + 1]['path'] == p: j += 1
            seg = np.arange(i, j + 1); W = int((trk[seg] & ~on[seg]).sum()); right = bool(on[i]) or bool(unk[i])
            d = kinds.setdefault(kind, dict(n=0, wrong=0, W=0)); d['n'] += 1; d['wrong'] += int(not right); d['W'] += W if not right else 0
            prevp, prevst = p, 'track'; i = j + 1; continue
        prevp = r['path']; prevst = r['st']; i += 1
    tms = [r['T'].get('tr', 0) + r['T'].get('h', 0) + r['T'].get('app', 0) for r in rows]
    res = dict(seq=seq, setting=setting, suf=suf, n=n, unk=int(unk.sum()), trk=int(trk.sum()), tv=int((trk & vis).sum()), vw=int((trk & vis & ~on).sum()),
               aw=int((trk & ~on).sum()), vis=int(vis.sum()), onvis=int((on & vis).sum()), vis3=int(v3.sum()), onvis3=int((on & v3).sum()),
               visstill=int((vis & (Z['speed'] <= 0.1) & (Z['still_s'] < 3)).sum()), onvisstill=int((on & vis & (Z['speed'] <= 0.1) & (Z['still_s'] < 3)).sum()),
               births=kinds, ms_trk_per_frame=float(np.mean(tms)))
    os.makedirs(f'{T31}/sc', exist_ok=True)
    json.dump(res, open(f'{T31}/sc/{tag}_{suf}.json', 'w'))
    np.savez_compressed(f'{T31}/sc/{tag}_{suf}.npz', trk=trk, vis=vis, on=on, unk=unk, u=u, v=v)
    return res


if __name__ == '__main__':
    r = score(*sys.argv[1:4]); print(json.dumps({k: v for k, v in r.items()}))
