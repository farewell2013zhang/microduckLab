"""t19/truth/geom19.py: per-frame camera-frame box corners (same pose chain as t7/truth.py main), shared by truth19.py."""
import sys, json, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from load import load, robotd_at
from cam import cam_pose
LX, LY, LZ = 0.45, 0.20, 0.25
RUNS9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'


def geom(tag, runs=RUNS9):
    """returns F (frames), d (n, 8, 3) corners in camera coords (x forward, y left, z up), dist (n,)"""
    D = load(tag, runs); R, T, F = D['R'], D['T'], D['F']
    sy = json.load(open(f'{runs}/{tag}.sync.json'))
    S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
    st = T['st']; tr = T['trunk']; ty = T['yaw']
    k = np.clip(np.searchsorted(st, F['sim_t']), 0, len(st) - 1)
    ex = np.abs(st[k] - F['sim_t']) < 1e-3
    tx = np.where(ex, tr[k, 0], np.interp(F['sim_t'], st, tr[:, 0]))
    tyy = np.where(ex, tr[k, 1], np.interp(F['sim_t'], st, tr[:, 1]))
    tw = np.where(ex, ty[k], np.interp(F['sim_t'], st, ty))
    rows = [r for r in D['rows'] if (r.get('follow') or {}).get('mover_w') is not None]
    ms = np.array([r['sim_t0'] for r in rows]); mp = np.array([r['follow']['mover_w'] for r in rows])
    o = np.argsort(ms); ms, mp = ms[o], mp[o]
    t = F['sim_t']
    mx, my = np.interp(t, ms, mp[:, 0]), np.interp(t, ms, mp[:, 1])
    pa = np.stack([np.interp(t - 0.2, ms, mp[:, 0]), np.interp(t - 0.2, ms, mp[:, 1])], 1)
    sp = np.hypot(mx - pa[:, 0], my - pa[:, 1]) / 0.2
    hdg = np.zeros(len(t)); h = 0.0
    for i in range(len(t)):
        if sp[i] > 0.05: h = np.arctan2(my[i] - pa[i, 1], mx[i] - pa[i, 0])
        hdg[i] = h
    cxs = np.array([[sx * LX / 2, sy_ * LY / 2] for sx in (-1, 1) for sy_ in (-1, 1)])
    d = np.zeros((len(t), 8, 3)); dist = np.zeros(len(t))
    for i in range(len(t)):
        hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
        C, Rwc = cam_pose(hd, tx[i], tyy[i], tw[i], now=True)
        c, s = np.cos(hdg[i]), np.sin(hdg[i])
        P = np.array([[mx[i] + c * a - s * b, my[i] + s * a + c * b, z] for a, b in cxs for z in (0.0, LZ)])
        d[i] = (P - C) @ Rwc; dist[i] = np.hypot(mx[i] - C[0], my[i] - C[1])
    return F, d, dist
