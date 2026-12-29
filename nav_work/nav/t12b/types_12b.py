# t8 copy of t7o/types_o.py (t8/runs, TRUTH=v score files)
"""t7o/types_o.py TAG...: wrong-lock episodes of t7o/score_ho.py by type: 'slide' (the frame before was on the mover),
'acq_turn' (new lock on background, camera yaw rate >= 20 deg/s at onset), 'acq_still' (new lock on background, slower
camera); 'stuck' = any episode >= 5 s. Prints count / seconds per type and one drawn example (score_ho draw) each."""
import sys, json, numpy as np, os
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load, robotd_at
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t12b/runs'; O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t12b'
for tag in sys.argv[1:]:
    S = json.load(open(f'{RUNS}/{tag}.score_live_v_h.json')); Z = np.load(f'{O}/frames_{tag}_live_v.npz')
    D = load(tag, RUNS); F = D['F']; sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
    Sa = robotd_at(D['R'], F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
    cy = np.unwrap(Sa['odom'][:, 2] + Sa['hy']); rt = np.degrees(np.abs(np.gradient(cy, F['sim_t'])))
    on = Z['on']; ty = {}
    for w in S['wrong']['list']:
        i = w['i']
        k = 'slide' if i > 0 and on[i - 1] else ('acq_turn' if rt[i] >= 20 else 'acq_still')
        for kk in (k, 'stuck') if w['dur'] >= 5 else (k,):
            e = ty.setdefault(kk, [0, 0.0, None]); e[0] += 1; e[1] += w['dur']
            if e[2] is None or (kk == 'stuck' and w['dur'] > e[3]):
                e[2] = f'{O}/draw/draw_{tag}_live/wrong_f{i}.jpg'; e.append(w['dur']) if len(e) == 3 else e.__setitem__(3, w['dur'])
    print(tag, {k: (v[0], round(v[1], 1), v[2]) for k, v in ty.items()})
