"""t8/why_8b.py: §41 conditional visible-wrong rates (online T8 vs offline h2) by target distance, box size, walking,
head turn; and slide-segment details (duration, ends back on target or not, box overlap)."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8')
from load import load, robotd_at
from why_8 import ONL, OFF
def per(tag, runs, mode, fz):
    Z = np.load(fz); trk, vis, on = Z['trk'], Z['vis'], Z['on']; n = len(trk)
    T = np.load(f'{runs}/{tag}.truth.npz'); T = {k: T[k][:n] for k in T.files}
    D = load(tag, runs); F = D['F']; sy = json.load(open(f'{runs}/{tag}.sync.json'))
    Sa = robotd_at(D['R'], F['stamp_mono'][:n] + sy['head_lag_ms'] * 1e6); t = F['sim_t'][:n]
    cy = np.unwrap(Sa['odom'][:, 2] + Sa['hy']); rt = np.degrees(np.abs(np.gradient(cy, t)))
    tx = np.interp(t, D['T']['st'], D['T']['trunk'][:, 0]); ty = np.interp(t, D['T']['st'], D['T']['trunk'][:, 1])
    sp = np.hypot(np.gradient(tx, t), np.gradient(ty, t))
    cu = np.where(np.isfinite(T['x0']), (T['x0'] + T['x1']) / 2, np.nan)
    return dict(tv=trk & vis, vw=trk & vis & ~on, dist=T['dist'], npx=T['npx_v'], walk=sp > 0.05, fast=rt >= 20, rt=rt,
                mspd=T['speed'], edge=(np.abs(cu - 180) > 120))
def tab(name, P):
    cat = lambda k: np.concatenate([p[k] for p in P])
    tv, vw = cat('tv'), cat('vw')
    def r(m): return f'{100 * vw[m].sum() / max(tv[m].sum(), 1):5.1f}% of {tv[m].sum():5d}'
    d, px = cat('dist'), cat('npx')
    print(f'== {name}: all {r(np.ones_like(tv))}')
    print('   dist  <1:', r(d < 1), ' 1-2:', r((d >= 1) & (d < 2)), ' 2-4:', r((d >= 2) & (d < 4)), ' >=4:', r(d >= 4))
    print('   box px <1500:', r(px < 1500), ' 1500-6000:', r((px >= 1500) & (px < 6000)), ' >=6000:', r(px >= 6000))
    w, f, ms = cat('walk'), cat('fast'), cat('mspd')
    print('   robot walking:', r(w), ' standing:', r(~w), '| turn fast:', r(f), ' slow:', r(~f), '| mover >0.1 m/s:', r(ms > 0.1), ' still:', r(ms <= 0.1))
    e = cat('edge'); print('   box centre near image side (|u-180|>120):', r(e), ' central:', r(~e))
    print('   share of track&vis frames: dist<1', f'{100 * (tv & (d < 1)).sum() / tv.sum():.0f}%', ' walking', f'{100 * (tv & w).sum() / tv.sum():.0f}%',
          ' px>=6000', f'{100 * (tv & (px >= 6000)).sum() / tv.sum():.0f}%', ' side', f'{100 * (tv & e).sum() / tv.sum():.0f}%')
PO = [per(*x) for x in ONL]; PF = [per(*x) for x in OFF]
tab('online t8r+t8r0+t8rn', PO); tab('online t8r', PO[:5]); tab('offline plain t7r', PF[:2]); tab('offline textured t7t', PF[2:])
# slide segments
R = json.load(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t8/why_8.json'))
for nm, rs in (('online', [r for r in R if r['tag'].startswith('t8')]), ('offline plain', [r for r in R if r['tag'].startswith('t7r')])):
    S = [(r, s) for r in rs for s in r['segs'] if s['ty'] == 'slide' and s['nvw'] > 0]
    durs = np.array([s['n'] / r['base']['fps'] for r, s in S]); nv = np.array([s['nvw'] for r, s in S])
    ov = np.array([s['ov0'] if s['ov0'] is not None else np.nan for r, s in S])
    print(f'== slide segs with visible-wrong ({nm}): {len(S)}; dur p50 {np.median(durs):.2f} s p90 {np.percentile(durs, 90):.2f}; vw frames p50 {np.median(nv)}'
          f'; share of slide vw frames in segs <=1 s {100 * nv[durs <= 1].sum() / nv.sum():.0f}%, 1-5 s {100 * nv[(durs > 1) & (durs <= 5)].sum() / nv.sum():.0f}%, >5 s {100 * nv[durs > 5].sum() / nv.sum():.0f}%'
          f'; tracker box overlaps true box at onset (>0.3 of its area) {100 * np.nanmean(ov > 0.3):.0f}%; dist<1 m at onset {100 * np.mean([s["dist"] < 1 for r, s in S]):.0f}%')
