"""t7i/replay_i.py TAG SRC OUT: output-only world prediction (no change to the tracker): reads runs/TAG.trk_aligned_Be7f{SRC}.jsonl,
camera pose per frame exactly as trk_h.py (robotd aligned + odometry, g7/cam.py), WorldPred (env WP_*) replaces u, v on
coasting frames; writes runs/TAG.trk_aligned_Be7f{OUT}.jsonl (field 'wp' = 1 where replaced)."""
import sys, json
import numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7i')
from load import load, robotd_at, RUNS
from cam import cam_pose
from world_pred import WorldPred
tag, src, dst = sys.argv[1:4]
D = load(tag); R, F = D['R'], D['F']
sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
K = [json.loads(l) for l in open(f'{RUNS}/{tag}.trk_aligned_Be7f{src}.jsonl')]
wp = WorldPred(); out = open(f'{RUNS}/{tag}.trk_aligned_Be7f{dst}.jsonl', 'w')
for k in K:
    i = k['i']
    hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, S['odom'][i][0], S['odom'][i][1], S['odom'][i][2], now=True)
    r = wp.step(float(F['sim_t'][i]), C, Rwc, k['st'], k['path'], k['u'], k['misses'], k['bb'], k['net'])
    k['wp'] = 0
    if r is not None: k['u'], k['v'] = r; k['wp'] = 1
    out.write(json.dumps(k) + '\n')
out.close()
