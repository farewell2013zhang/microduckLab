"""t7t/diag_a.py TAG: design 055 T7t task A - why "flag the edges, then track" fails on the plain box.
Replays the real tracker exactly as t7/trk.py 'aligned' (same inputs, same order; netBb18 net every 2nd frame + vpy Tracker)
and per frame records against the camera truth (t7/truth.py box colour inside the projected box +20 px):
  net frames: box px, net-flagged px on the box, flagged px in a 12 px ring outside the box (edge spill), flagged px elsewhere;
              net blobs touching the box and their tracker candidate state (hits, travel, light, measured, speed) vs the
              acquire rule (light <= 0.5, hits >= 3, travel >= 8 px; acquire takes the FASTEST candidate's group);
              fastest candidate on / off the box;
  all frames: tracker state, object mask px on / off the box, target points (tg_pts) on the box;
  contrast:   box vs 12 px ring: mean Lab difference (dE), mean Sobel magnitude inside the box (eroded 3 px) vs on its outline.
Out: t7/runs/TAG.diag_a.jsonl (one row per frame)."""
import sys, os, json, math
import numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
sys.path.insert(0, os.path.expanduser('~/MicroduckLab/vision-rs'))
from load import load, robotd_at, RUNS
from cam import cam_pose, F as FPX, CX, CY
from truth import box_mask
import vpy, torch
from motion_net import Runner
torch.set_num_threads(1); vpy.set_threads(1)

tag = sys.argv[1]
D = load(tag); R, F = D['R'], D['F']
sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
Z = np.load(f'{RUNS}/{tag}.truth.npz')
S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]]); P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
net = Runner('Bb'); trk = vpy.Tracker(np.ascontiguousarray(K))
out = open(f'{RUNS}/{tag}.diag_a.jsonl', 'w')
k3 = np.ones((3, 3), np.uint8); k25 = np.ones((25, 25), np.uint8)
prev = None; nn = 0; pose_prev = None; floor_prev = None
n = min(len(F['path']), len(Z['sim_t']))
for i in range(n):
    hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, S['odom'][i][0], S['odom'][i][1], S['odom'][i][2], now=True); Rc = Rwc @ P
    if pose_prev is None or F['sim_t'][i] - F['sim_t'][i - 1] > 0.2:
        rel, stp = np.eye(3), np.zeros(3)
    else:
        R0, C0 = pose_prev; rel = Rc.T @ R0; stp = Rc.T @ (C0 - C)
    normal = Rc.T @ np.array([0, 0, -1.0]); height = float(C[2])
    bgr = cv2.imread(F['path'][i]); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    no = None
    if prev is not None and nn % 2 == 0:
        no = net(rgb, prev, rel, stp, floor_prev[0], floor_prev[1], K)
    nn += 1
    Hm = K @ (rel + np.outer(stp, normal) / max(height, 1e-6)) @ np.linalg.inv(K)
    rn = None
    if no is not None:
        rn = {'mask': np.ascontiguousarray(no['mask'], np.uint8), 'light': np.ascontiguousarray(no['light'], np.float32),
              'q_lo': np.ascontiguousarray(no['q_lo'], np.float32), 'light_lo': np.ascontiguousarray(no['light_lo'], np.float32)}
    st, u, v, sc, half = trk.update(np.ascontiguousarray(rgb), np.ascontiguousarray(Hm), (float(-normal[0]), float(-normal[1])), rn)
    row = {'i': i, 'st': st, 'u': u, 'v': v, 'path': trk.lock_path, 'net': no is not None}
    # truth box pixels (as t7/score.py: box colour inside the projected box + 20 px)
    bm = np.zeros(bgr.shape[:2], bool)
    if Z['npx'][i] > 0 and np.isfinite(Z['x0'][i]):
        pm = np.zeros(bm.shape, bool)
        pm[max(0, int(Z['y0'][i]) - 20):max(0, int(Z['y1'][i]) + 21), max(0, int(Z['x0'][i]) - 20):max(0, int(Z['x1'][i]) + 21)] = True
        bm = box_mask(bgr) & pm
    nb = int(bm.sum()); row['box_px'] = nb
    if nb >= 40:
        b8 = bm.astype(np.uint8)
        ring = (cv2.dilate(b8, k25) > 0) & ~bm
        inner = cv2.erode(b8, k3, iterations=3) > 0
        edge = (cv2.dilate(b8, k3) > 0) & ~(cv2.erode(b8, k3) > 0)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 0] *= 100 / 255; lab[..., 1:] -= 128
        row['dE'] = float(np.linalg.norm(lab[bm].mean(0) - lab[ring].mean(0))) if ring.any() else None
        row['dL'] = float(lab[bm, 0].mean() - lab[ring, 0].mean()) if ring.any() else None
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        row['grad_in'] = float(mag[inner].mean()) if inner.any() else None
        row['grad_edge'] = float(mag[edge].mean())
        row['grad_ring'] = float(mag[ring].mean()) if ring.any() else None
        if no is not None:
            m = no['mask'] > 0
            row['flag_box'] = int((m & bm).sum()); row['flag_ring'] = int((m & ring).sum()); row['flag_else'] = int((m & ~bm & ~ring).sum())
            near = cv2.dilate(b8, k3, iterations=2) > 0
            cs = trk.cands
            on, off = [], []
            labs = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[1] if m.any() else None
            for c in cs:   # (u, v, fx, fy, hits, travel, label, area, light, measured, seethru)
                d = dict(hits=c[4], travel=round(c[5], 1), area=c[7], light=round(c[8], 2), measured=c[9], speed=round(math.hypot(c[2], c[3]), 2),
                         seethru=c[10], ok=bool(c[8] <= 0.5 and c[4] >= 3 and c[5] >= 8))
                ui, vi = int(min(359, max(0, c[0]))), int(min(639, max(0, c[1])))
                touch = bool(near[vi, ui])
                if labs is not None and not touch:
                    lm = labs == labs[vi, ui] if m[vi, ui] else None
                    touch = bool(lm is not None and (lm & near).any())
                (on if touch else off).append(d)
            row['cands_on'] = on; row['n_cands_off'] = len(off)
            row['fast_off'] = max([d['speed'] for d in off], default=0.0); row['fast_on'] = max([d['speed'] for d in on], default=0.0)
            row['off_ok'] = int(sum(d['ok'] for d in off))
    if st == 'track':
        om = trk.object_mask
        if om is not None:
            om = om > 0; row['om_px'] = int(om.sum())
            bd = cv2.dilate(bm.astype(np.uint8), k3, iterations=2) > 0
            row['om_on'] = int((om & bd).sum())
        tp = trk.tg_pts
        if len(tp):
            bd = cv2.dilate(bm.astype(np.uint8), k3, iterations=2) > 0
            xi = np.clip(tp[:, 0].astype(int), 0, 359); yi = np.clip(tp[:, 1].astype(int), 0, 639)
            row['tg_n'] = int(len(tp)); row['tg_on'] = int(bd[yi, xi].sum())
    out.write(json.dumps(row) + '\n')
    prev = rgb; pose_prev = (Rc, C); floor_prev = (normal, height)
    if i % 1000 == 0: out.flush(); print(i, st, flush=True)
out.close()
