"""t7i/look_i.py TAG MODE F0 F1: per-frame dump (truth used, calibration clip only) incl. true range/azimuth vs WorldPred's."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7i')
from load import load, robotd_at, RUNS
from cam import cam_pose
from world_pred import WorldPred
tag, mode, f0, f1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
D = load(tag); F = D['F']; sy = json.load(open(f'{RUNS}/{tag}.sync.json')); S = robotd_at(D['R'], F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
Z = np.load(f'{RUNS}/{tag}.truth.npz'); z = np.load(f'frames_{tag}_{mode}.npz')
K = [json.loads(l) for l in open(f'{RUNS}/{tag}.trk_{mode}.jsonl')]
T = D['T']; t = Z['sim_t']; tx = np.interp(t, T['st'], T['trunk'][:, 0]); ty = np.interp(t, T['st'], T['trunk'][:, 1]); tw = np.interp(t, T['st'], T['yaw'])
wp = WorldPred()
for i in range(max(0, f0 - 400), f1):
    k = K[i]; hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, S['odom'][i][0], S['odom'][i][1], S['odom'][i][2], now=True)
    Ct, Rt = cam_pose(hd, tx[i], ty[i], tw[i], now=True)
    src = json.loads(open(f'{RUNS}/{tag}.trk_aligned_Be7f_h2.jsonl').readline()) if False else None
    wp.step(float(t[i]), C, Rwc, k['st'], k['path'], k['u'], k['misses'], k['bb'], k['net'])
    if i < f0: continue
    hdg = np.arctan2(Rwc[1, 0], Rwc[0, 0]); hdt = np.arctan2(Rt[1, 0], Rt[0, 0])
    tr = np.hypot(Z['mx'][i] - Ct[0], Z['my'][i] - Ct[1]); ta = np.degrees(np.angle(np.exp(1j * (np.arctan2(Z['my'][i] - Ct[1], Z['mx'][i] - Ct[0]) - hdt))))
    if wp.P is not None:
        er = np.hypot(*(wp.P - C[:2])); ea = np.degrees(np.angle(np.exp(1j * (np.arctan2(wp.P[1] - C[1], wp.P[0] - C[0]) - hdg))))
    else: er = ea = np.nan
    print(f"{i} {k['st'][0]} m{k['misses']} n{int(k['net'])} vis{int(z['vis'][i])} on{int(z['on'][i])} herr {z['herr'][i]:5.0f} uv {z['u'][i]:6.0f},{z['v'][i]:6.0f} bb {k['bb']} true pu {Z['pu'][i]:5.0f},{Z['pv'][i]:5.0f} r {tr:.2f} az {ta:6.1f} | wp r {er:.2f} az {ea:6.1f} vel {wp.vel.round(2)} spd {Z['speed'][i]:.2f}")
