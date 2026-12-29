"""t13b/twinio.py: shared loaders for T13b (twin recordings -> net inputs / truth). setup() as t7t/twin_eval7t.setup but for
any runs dir and without the frame sampling; truth(): T7v truth mask + cannot-tell flag with the run's own mover colour/size
(t13b runs: truth_13b.configure; other runs: the orange eval box of t7/truth.py)."""
import sys, json, re, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t7', f'{N}/g7', f'{N}/t13c', '/Users/samsung-pc/MicroduckLab/vision-sim'):
    if p not in sys.path: sys.path.insert(0, p)
from load import load, robotd_at
from cam import qmat, F as FPX, CX, CY, CAM_DL, CAM_DH
import truth_13c as TT
K_FULL = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]])
RUNS = {'t7': f'{N}/t7/runs', 't11': f'{N}/t11/runs', 't9': f'{N}/t9/runs', 't13b': f'{N}/t13b/runs', 't13c': f'{N}/t13c/runs'}


def runs_of(tag):
    return RUNS[tag[:4]] if tag[:4] in ('t13b', 't13c') else RUNS['t11'] if tag.startswith('t11') else RUNS['t9'] if tag.startswith('t9') else RUNS['t7']


def setup(tag):
    runs = runs_of(tag)
    if tag[:4] in ('t13b', 't13c'): TT.configure(tag)
    else:
        TT.LX, TT.LY, TT.LZ = 0.45, 0.20, 0.25; TT.HSV_LO, TT.HSV_HI = np.array([5, 180, 40]), np.array([16, 255, 255])
    D = load(tag, runs); R, F, T = D['R'], D['F'], D['T']; sy = json.load(open(f'{runs}/{tag}.sync.json'))
    Z = np.load(f'{runs}/{tag}.truth.npz')
    S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
    st = T['st']; q = T['quat'].copy()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0: q[i] = -q[i]
    P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
    def li(a, t): return np.array([np.interp(t, st, a[:, j]) for j in range(a.shape[1])])
    def pose(i):
        t = F['sim_t'][i]; qq = li(q, t); qq /= np.linalg.norm(qq); p = li(T['trunk'], t)
        Rt = qmat(qq); Rwc = Rt @ qmat(S['tq'][i]); C = p + Rt @ S['tpos'][i]
        C = C + Rwc @ np.array([0.0, CAM_DL, 0.0]) + np.array([0.0, 0.0, CAM_DH]); return Rwc @ P, C
    dt = np.diff(F['sim_t'])
    step_ok = np.r_[False, np.abs(dt - 0.06) < 0.01]          # frame i follows i-1 by one camera period
    inrange = (F['sim_t'] > st[0]) & (F['sim_t'] < st[-1])
    return F, Z, pose, step_ok & inrange


def truth(bgr, Z, i):
    """(mask, amb) full size; mask empty when the box is not projected."""
    return TT.truth_v(bgr, Z, i)


def cam_step(pose, i, j):
    """Camera step j -> i as the net takes it: rel, step, normal (at j), height (at j)."""
    R1, C1 = pose(i); R0, C0 = pose(j)
    return R1.T @ R0, R1.T @ (C0 - C1), R0.T @ np.array([0, 0, -1.0]), float(C0[2])
