"""vmh_export.py TAG: vmh_TAG.npz (world-frame 4-theta sums per frame, truth projection) -> vmh_TAG.txt rows
"sim_t s4 c4 w" in the ROBOT frame (world angle - true body yaw at that time) for slam_replay CAM_MH (17.34).
On the robot the camera gives these directly (pitch/roll from IMU + head; no yaw needed)."""
import sys, json, math, numpy as np
TAG = sys.argv[1]
P = np.load(f'vmh_{TAG}.npz')['P']
R = [json.loads(l) for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/g/gx4_s{TAG}.jsonl') if l.startswith('{"d_odom')]
t = np.array([r['sim_t'] for r in R]); yaw = np.unwrap([r['truth'][2] for r in R])
with open(f'vmh_{TAG}.txt', 'w') as f:
    for n, st, tr, c4, s4, w, ns in P:
        if w <= 0: continue
        y = 4 * float(np.interp(st, t, yaw))
        f.write(f'{st:.3f} {s4 * math.cos(y) - c4 * math.sin(y):.4f} {c4 * math.cos(y) + s4 * math.sin(y):.4f} {w:.4f}\n')
print(TAG, len(P), 'frames written')
