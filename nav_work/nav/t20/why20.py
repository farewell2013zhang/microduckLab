"""t20/why20.py = t19/why19.py with t20 paths (t20/sc + t20/out first, then t19)."""
"""t11/why_11.py: copy of t9/why_9.py; off mode = the 12 TUNING recordings (t9/runs t9b/t9f1/t9f2/t9f12 x 37/39/42),
live mode = t11/runs. Output t11/why_13_off.json / why_12_live.json; it also prints carried-lock prediction-correct (T11 metric).
t9/why_9.py: design 055 T9 - the §41 (t8/why_8.py) segment types on T9 outputs. one() is why_8.one with an optional
tracker-row file. Modes:
  why_9.py off VAR...      offline replays t9/out/TAG.trk_rp_VAR.jsonl (17 recordings): pooled visible-wrong, slide share,
                           kept-visible, on-target frames per variant + paired per recording vs the first VAR
  why_9.py live TAG...     closed-loop runs in t9/runs (conv'd trk_live rows, t9/frames_TAG_live_v.npz) -> t9/why_12_live.json"""
import sys, json, os, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load, robotd_at
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t20'
import os.path as _op
_pick = lambda a, b: a if _op.exists(a) else b
R8, R7 = f'{N}/t8/runs', f'{N}/t7/runs'
R9 = f'{N}/t9/runs'
RECS = [(f'{a}_l_s{s}', R9) for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
TYPES = ('fresh', 'relock', 'switch', 'slide', 'hidden')


def segs(b, merge=3):
    out = []; i = 0
    while i < len(b):
        if b[i]:
            j = i
            while j < len(b) and b[j]: j += 1
            if out and i - out[-1][1] <= merge: out[-1] = (out[-1][0], j)
            else: out.append((i, j))
            i = j
        else: i += 1
    return out


def one(tag, runs, mode, fz, trkf=None):
    Z = np.load(fz); trk, vis, on = Z['trk'], Z['vis'], Z['on']; n = len(trk)
    K = [json.loads(l) for l in open(trkf or f'{runs}/{tag}.trk_{mode}.jsonl')][:n]
    T = np.load(f'{runs}/{tag}.truth.npz'); T = {k: T[k][:n] for k in T.files}
    D = load(tag, runs); F = D['F']; sy = json.load(open(f'{runs}/{tag}.sync.json'))
    Sa = robotd_at(D['R'], F['stamp_mono'][:n] + sy['head_lag_ms'] * 1e6)
    t = F['sim_t'][:n]; fps = 1 / np.median(np.diff(t))
    cy = np.unwrap(Sa['odom'][:, 2] + Sa['hy']); rt = np.degrees(np.abs(np.gradient(cy, t)))
    fast = rt >= 20; fast3 = np.r_[np.zeros(3, bool), fast[:-3]]
    # lock id: online logs it; offline: count acquire -> track transitions
    if 'id' in K[0]: lid = np.array([k.get('id', 0) for k in K])
    else: lid = np.cumsum(np.r_[0, [(K[i]['st'] == 'track') and K[i - 1]['st'] != 'track' for i in range(1, n)]])
    path = [k.get('path') or '' for k in K]
    bb = [k['bb'] for k in K]
    wrong = trk & ~on; vw = trk & vis & ~on
    newlock = np.r_[trk[0], trk[1:] & (~trk[:-1] | (lid[1:] != lid[:-1]))]
    L1 = int(round(fps))
    out = []
    for a, b in segs(wrong):
        if newlock[a] or a == 0:
            ty = 'relock' if on[max(0, a - L1):a].any() else 'fresh'
        elif path[a] != path[a - 1] and path[a].startswith('switch'):
            ty = 'switch'
        elif on[a - 1]:
            ty = 'slide'
        else:
            ty = 'hidden'
        # overlap of the tracker's box with the true projected box at onset and the frame before
        def ov(i):
            if bb[i] is None or not np.isfinite(T['x0'][i]): return None
            x0, y0, x1, y1 = bb[i]; ix = max(0, min(x1, T['x1'][i]) - max(x0, T['x0'][i])); iy = max(0, min(y1, T['y1'][i]) - max(y0, T['y0'][i]))
            ar = max(1, (x1 - x0) * (y1 - y0)); return float(ix * iy / ar)
        out.append(dict(i=int(a), n=int(b - a), nvw=int(vw[a:b].sum()), ty=ty, vis0=bool(vis[a]), fast=bool(fast[a]), fast3=bool(fast3[a]),
                        ov0=ov(a), ovm1=ov(a - 1) if a > 0 else None, dist=float(T['dist'][a]), npx=float(T['npx_v'][a])))
    on_lock = np.nonzero(newlock)[0]
    base = dict(frames=n, fps=float(fps), vis=int(vis.sum()), tv=int((trk & vis).sum()), vw=int(vw.sum()),
                fast_all=float(fast.mean()), fast_vis=float(fast[vis].mean()) if vis.any() else np.nan,
                fast_tv=float(fast[trk & vis].mean()) if (trk & vis).any() else np.nan,
                n_onsets=len(on_lock), onsets_fast=int(fast[on_lock].sum()), onsets_fast3=int(fast3[on_lock].sum()),
                onsets_ok=int(on[on_lock].sum()), onsets_ok_fast=int((fast & on)[on_lock].sum()),
                onsets_ok_fast3=int((fast3 & on)[on_lock].sum()),
                tv_fast=int((trk & vis & fast).sum()), vw_fast=int((vw & fast).sum()),
                dist_vis=np.percentile(T['dist'][vis], [25, 50, 75]).tolist() if vis.any() else None)
    return dict(tag=tag, base=base, segs=out)



def summ(res):
    tv = sum(r['base']['tv'] for r in res); vw = sum(r['base']['vw'] for r in res)
    ty = {t: sum(s['nvw'] for r in res for s in r['segs'] if s['ty'] == t) for t in TYPES}
    nseg = {t: sum(1 for r in res for s in r['segs'] if s['ty'] == t and s['nvw'] > 0) for t in TYPES}
    return dict(tv=tv, vw=vw, vwp=100 * vw / max(tv, 1), ty=ty, nseg=nseg, slide_share=100 * ty['slide'] / max(vw, 1))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'off':
        V = sys.argv[2:]; P = {}
        for v in V:
            res = []; kept = []; on = 0; vis = 0
            for tag, runs in RECS:
                fz = _pick(f'{O}/sc/frames_{tag}_rp_{v}_v19.npz', f'{N}/t19/truth/frames_{tag}_rp_{v}_v19.npz')
                if not os.path.exists(fz): continue
                r = one(tag, runs, None, fz, _pick(f'{O}/out/{tag}.trk_rp_{v}.jsonl', f'{N}/t19/out/{tag}.trk_rp_{v}.jsonl')); res.append(r)
                Z = np.load(fz); on += int((Z['trk'] & Z['vis'] & Z['on']).sum()); vis += int(Z['vis'].sum())
                S = json.load(open(_pick(f'{O}/sc/out/{tag}.score_rp_{v}_v19_h.json', f'{N}/t19/truth/out/{tag}.score_rp_{v}_v19_h.json'))); kept.append(S['h']['kept_vis_pct'])
                r['pc'] = S['h'].get('pred_carried_share'); r['pcn'] = S['h'].get('pred_carried_n'); r['pold'] = S['h'].get('pred_correct_share')
                r['kept'] = S['h']['kept_vis_pct']; r['on'] = int((Z['trk'] & Z['vis'] & Z['on']).sum())
            P[v] = {r['tag']: r for r in res}
            s = summ(res)
            pcn = sum(r.get('pcn') or 0 for r in res); pck = sum((r.get('pc') or 0) * (r.get('pcn') or 0) for r in res)
            print(f"{v:6s} carried-lock prediction-correct pooled {100*pck/max(pcn,1):.1f}% of {pcn} frames; old per-recording mean {100*np.mean([r['pold'] for r in res if r.get('pold') is not None]):.1f}%")
            print(f"{v:6s} n={len(res):2d}  tracked-visible {s['tv']:6d}  vis-wrong {s['vw']:5d} = {s['vwp']:5.1f}%  slide {s['ty']['slide']:4d} ({s['nseg']['slide']} segs, {s['slide_share']:.0f}% of vw)  "
                  f"fresh {s['ty']['fresh']:4d}  relock {s['ty']['relock']}  switch {s['ty']['switch']}  hidden {s['ty']['hidden']}  on-target {on} of visible {vis} ({100*on/max(vis,1):.1f}%)  kept-visible mean {np.mean(kept):.1f}")
        b = V[0]
        for v in V[1:]:
            com = [t for t in P[v] if t in P[b]]
            d = lambda f: [f(P[v][t]) - f(P[b][t]) for t in com]
            vwr = lambda r: 100 * r['base']['vw'] / max(r['base']['tv'], 1)
            sl = lambda r: sum(s['nvw'] for s in r['segs'] if s['ty'] == 'slide')
            print(f'paired {v} - {b} over {len(com)} recordings: on-target frames ' + ' '.join(str(x) for x in d(lambda r: r['on'])) +
                  f'\n   slide vw frames ' + ' '.join(str(x) for x in d(sl)) + f'\n   vis-wrong % ' + ' '.join(f'{x:+.1f}' for x in d(vwr)) +
                  f'\n   kept-visible ' + ' '.join(f'{x:+.1f}' for x in d(lambda r: r['kept'])))
        json.dump({v: list(P[v].values()) for v in V}, open(f'{O}/why_13_off.json', 'w'))
    else:
        f = f'{O}/why_12_live.json'; D = json.load(open(f)) if os.path.exists(f) else {}
        for tag in sys.argv[2:]:
            # WHY_RUNS / WHY_FZ: score runs of another round (e.g. T9 t9f1 in t9/runs, frames npz in t9/) with the same code
            D[tag] = one(tag, os.environ.get('WHY_RUNS', f'{O}/runs'), 'live', f"{os.environ.get('WHY_FZ', O)}/frames_{tag}_live_v.npz")
        json.dump(D, open(f, 'w')); print('saved', f, len(D))
