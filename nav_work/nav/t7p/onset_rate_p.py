"""t7p/onset_rate_p.py TAG...: camera yaw rate (robotd odom yaw + head yaw, aligned) at each new lock onset of the T7o live
tracker (live rows mapped to frames: trk_live.jsonl id change), split by correct (on the mover at onset or within 3 frames) / wrong."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load, robotd_at
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7o/runs'; O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7o'
allc, allw = [], []
for tag in sys.argv[1:]:
    Z = np.load(f'{O}/frames_{tag}_live.npz'); D = load(tag, RUNS); F = D['F']; sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
    Sa = robotd_at(D['R'], F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
    cy = np.unwrap(Sa['odom'][:, 2] + Sa['hy']); rt = np.degrees(np.abs(np.gradient(cy, F['sim_t'])))
    L = [json.loads(l) for l in open(f'{RUNS}/{tag}.trk_live.jsonl')]
    ids = np.array([x.get('id', 0) for x in L]); on = Z['on']; trk = Z['trk']
    c, w = [], []
    for i in range(1, len(L)):
        if ids[i] != ids[i - 1] or (L[i].get('path') != L[i - 1].get('path') and trk[i] and trk[i-1]):
            if not trk[i]: continue
            r = rt[max(0, i - 3):i + 1].max()
            (c if on[i:i + 4].any() else w).append(r)
    allc += c; allw += w
    print(tag, 'onsets correct', len(c), 'wrong', len(w))
for th in (30, 45, 60, 75, 90, 120):
    print(f'thr {th}: suppressed correct {np.mean(np.array(allc) >= th):.2f} ({np.sum(np.array(allc)>=th)}/{len(allc)}), wrong {np.mean(np.array(allw) >= th):.2f} ({np.sum(np.array(allw)>=th)}/{len(allw)})')
print('pct correct', np.percentile(allc, [10, 50, 90]).round(0), 'wrong', np.percentile(allw, [10, 50, 90]).round(0))
