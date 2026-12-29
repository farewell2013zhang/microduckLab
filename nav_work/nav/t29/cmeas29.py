"""t29/cmeas29.py SUF: direction C measurement (not built): near large target frames that are visible but not kept (lost-kept), and how
often ToF covers the target with a 'moving surface' (a hit cell whose place was free 0.2-0.6 s before) or at least hit cells on it.
Near large = truth distance < NEAR m and truth box area >= AREA of the image. Truth (v19) only for selecting / scoring frames."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29')
import tof29 as T
from load import load, robotd_at
from cam import cam_pose
from common import K, P
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; suf = sys.argv[1]; NEAR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8; AREA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.15
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
tot = dict(n=0, cov=0, hit=0, moved=0, still=0, floor_only=0, kept_n=0, kept_moved=0)
for tag in TAGS:
    D = load(tag, T.RUNS); R, F = D['R'], D['F']
    sy = json.load(open(f'{T.RUNS}/{tag}.sync.json')); S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); fz = np.load(f'{N}/t29/sc/frames_{tag}_rp_{suf}_v19.npz'); vis, on = fz['vis'], fz['on']
    Tf = T.rec(tag); n = min(len(vis), len(F['sim_t']))
    for i in range(n):
        if not vis[i] or Z['dist'][i] >= NEAR or not np.isfinite(Z['x0'][i]): continue
        x0, y0, x1, y1 = Z['x0'][i], Z['y0'][i], Z['x1'][i], Z['y1'][i]
        if (x1 - x0) * (y1 - y0) < AREA * 360 * 640: continue
        hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
        C, Rwc = cam_pose(hd, S['odom'][i][0], S['odom'][i][1], S['odom'][i][2], now=True); Rc = Rwc @ P
        k = T.row_at(Tf, float(F['sim_t'][i])); key = 'kept' if on[i] else 'lost'
        c = dict(cov=0, hit=0, moved=0, still=0, floor=0)
        if k >= 0:
            u, v, z, ok = T.cells_px(Tf, k, Rc, C, K)
            for j in np.where(ok & (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1))[0]:
                c['cov'] += 1; cl = Tf['cls'][k, j]
                if cl == 1: c['floor'] += 1
                if cl == 2:
                    c['hit'] += 1; a, b = T.still_score(Tf, k, j)
                    c['moved'] += int(b > 0); c['still'] += int(a > 0 and b == 0)
        if key == 'kept':
            tot['kept_n'] += 1; tot['kept_moved'] += int(c['moved'] > 0); continue
        tot['n'] += 1; tot['cov'] += int(c['cov'] > 0); tot['hit'] += int(c['hit'] > 0); tot['moved'] += int(c['moved'] > 0)
        tot['still'] += int(c['still'] > 0 and c['moved'] == 0); tot['floor_only'] += int(c['cov'] > 0 and c['hit'] == 0)
    print(tag, dict(tot), flush=True)
n = max(tot['n'], 1)
print(f"C near<{NEAR}m area>={AREA}: lost-kept frames {tot['n']}; ToF covers target {100 * tot['cov'] / n:.1f}%, hit cells on it {100 * tot['hit'] / n:.1f}%, "
      f"'moving surface' (free before) {100 * tot['moved'] / n:.1f}%, still-only {100 * tot['still'] / n:.1f}%, floor-only {100 * tot['floor_only'] / n:.1f}% | "
      f"kept near-large frames {tot['kept_n']} with moving surface {100 * tot['kept_moved'] / max(tot['kept_n'], 1):.1f}%")
