"""t7/netcheck.py TAG [N]: design 055 T7 diagnosis - the motion net Bb alone on the twin frames (aligned camera step):
box recall (share of visible box pixels the net calls moving, mover > 0.1 m/s) and false 'moving' pixels outside the
box (frames with the box hidden or still), to tell the net's domain gap from the tracker's logic."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
from load import load, robotd_at, RUNS
from cam import cam_pose, F as FPX, CX, CY
from truth import box_mask
import torch; torch.set_num_threads(1)
from motion_net import Runner
tag = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
D = load(tag); R, F = D['R'], D['F']; sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
Z = np.load(f'{RUNS}/{tag}.truth.npz')
S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]]); P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
net = Runner('Bb'); rng = np.random.default_rng(0)
def pose(i):
    hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, *S['odom'][i], now=True); return Rwc @ P, C
ok = np.r_[False, np.abs(np.diff(Z['sim_t']) - 0.06) < 0.01]
mv = np.nonzero(ok & (Z['npx'] >= 400) & (Z['speed'] > 0.1))[0]; bg = np.nonzero(ok & ((Z['npx'] == 0) | (Z['speed'] < 0.02)))[0]
out = {}
for nm, idx in (('box_moving', mv), ('no_mover', bg)):
    sel = rng.choice(idx, min(N, len(idx)), replace=False); rec, fp, rate = [], [], []
    for i in sel:
        R1, C1 = pose(i); R0, C0 = pose(i - 1)
        rel = R1.T @ R0; stp = R1.T @ (C0 - C1); n0 = R0.T @ np.array([0, 0, -1.0])
        a = cv2.cvtColor(cv2.imread(F['path'][i]), cv2.COLOR_BGR2RGB); b = cv2.cvtColor(cv2.imread(F['path'][i - 1]), cv2.COLOR_BGR2RGB)
        m = net(a, b, rel, stp, n0, float(C0[2]), K)['mask'] > 0
        bm = box_mask(cv2.imread(F['path'][i])) if Z['npx'][i] > 0 else np.zeros(m.shape, bool)
        if nm == 'box_moving': rec.append(m[bm].mean())
        fp.append(m[~cv2.dilate(bm.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)].mean())
        rate.append(np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))) / 0.06)
    rate = np.array(rate); fp = np.array(fp)
    out[nm] = dict(n=len(sel), box_recall_p50=float(np.median(rec)) if rec else None, box_any_flag_pct=float(100 * np.mean(np.array(rec) > 0.02)) if rec else None,
                   bg_fp_pct_mean=float(100 * fp.mean()), frames_with_bg_fp_gt0p5pct=float(100 * np.mean(fp > 0.005)),
                   bg_fp_slow_cam=float(100 * fp[rate < 20].mean()) if (rate < 20).any() else None, bg_fp_fast_cam=float(100 * fp[rate >= 20].mean()) if (rate >= 20).any() else None)
    print(nm, out[nm], flush=True)
json.dump(out, open(f'{RUNS}/{tag}.netcheck.json', 'w'), indent=1)
