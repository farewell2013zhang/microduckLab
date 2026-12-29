"""t8/why_8.py: design 055 §41 - why online visible-wrong (T8) is high. Analysis only (no tracker runs).
Per run: wrong segments as score_h8 (wrong = track & ~on, runs merged over <= 3 frames), weighted by their VISIBLE-wrong
frames (track & vis & ~on, the numerator of 'visible-wrong'). Onset type from the tracker's own log (lock id, lock path):
  fresh   : lock id new at onset (acquire -> track) and no on-target frame in the 1 s before
  relock  : lock id new at onset, but the target was locked (on) within the 1 s before (lost, then re-acquired wrong)
  switch  : same lock id, lock path changed to 'switch@' at onset (tracker's own rival switch)
  slide   : same lock id and path, previous frame on target (point drifts off the mover)
  hidden  : same lock id and path, previous frame not scored on (target hidden: coast tail) / other
Fast turn: camera yaw rate (odometry yaw + aligned head yaw, as types_8) >= 20 deg/s; also at onset-3 frames (0.18 s
earlier) to exclude the head reacting to the wrong lock itself.
Usage: why_8.py [--offline]  -> prints tables; writes t8/why_8.json."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load, robotd_at
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8'
ONL = [(f'{a}_l_s{s}', f'{O}/runs', 'live', f'{O}/frames_{a}_l_s{s}_live_v.npz') for a in ('t8r', 't8r0', 't8rn') for s in (38, 40, 41, 43, 44)]
T7 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7/runs'; T7H = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7h'
OFF = [('t7r_l_s8', T7, 'aligned_Be7f_h2', f'{T7H}/frames_t7r_l_s8_aligned_Be7f_h2_v.npz'),
       ('t7r_l_s9', T7, 'aligned_Be7f_h2', f'{T7H}/frames_t7r_l_s9_aligned_Be7f_h2_v.npz'),
       ('t7t_l_s8', T7, 'aligned_Be7f_h2b', f'{T7H}/frames_t7t_l_s8_aligned_Be7f_h2b_v.npz'),
       ('t7t_l_s9', T7, 'aligned_Be7f_h2', f'{T7H}/frames_t7t_l_s9_aligned_Be7f_h2_v.npz')]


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


def one(tag, runs, mode, fz):
    Z = np.load(fz); trk, vis, on = Z['trk'], Z['vis'], Z['on']; n = len(trk)
    K = [json.loads(l) for l in open(f'{runs}/{tag}.trk_{mode}.jsonl')][:n]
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


if __name__ == '__main__':
    R = [one(*x) for x in ONL + OFF]
    json.dump(R, open(f'{O}/why_8.json', 'w'))
    print('saved', f'{O}/why_8.json')
