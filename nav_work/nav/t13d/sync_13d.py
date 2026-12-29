# t8 copy of t7o/sync_o.py (t8/runs, TRUTH=v score files)
# t7o/sync_o.py: copy of t7/sync.py reading t7o/runs.
"""t7/sync.py TAG: design 055 T7 - what the twin camera timestamp is and how far the head reading is from it.
Clocks: robotd t_ns and the recorder use CLOCK_MONOTONIC; the twin's camera stamp is (sim time, CLOCK_REALTIME at the
scene copy) -> converted to monotonic with the recorder's realtime-monotonic offset ('stamp_mono').
1. robotd head yaw (joint 7) / odometry yaw vs the simulator's truth read by the twin (body op 'read', monotonic before/after);
2. image yaw steps between consecutive frames vs truth camera yaw (trunk + head joint) by sim time and vs robotd by stamp_mono;
3. delivery latency of frames; head-yaw error of pairings: aligned (robotd at stamp_mono + lag) vs the newest state at receive.
Writes TAG.sync.json."""
import sys, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
from load import load, robotd_at, latest_before, RUNS
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13d/runs'  # t7o copy

tag = sys.argv[1]
D = load(tag, RUNS); R, T, F = D['R'], D['T'], D['F']
out = {}
st, hyt, tmono = T['st'], T['hy_true'], T['mono']
tns = R['t_ns'].astype(float)
Ls = np.arange(-150, 151, 2)
# sim time vs wall: the twin steps 20 ms batches and renders on the step thread every 3rd batch
r = T['fit_res_ms']
out['sim_vs_mono_res_ms'] = [float(np.percentile(r, q)) for q in (5, 50, 95)]
print('sim time - linear(mono) at body reads, ms p5/50/95', np.round(out['sim_vs_mono_res_ms'], 1))
# 1. robotd head yaw vs truth
rate = np.gradient(hyt, tmono / 1e9)
mv = np.abs(rate) > 0.3
def rms_lag(L):
    return float(np.sqrt(np.mean((np.interp(tmono + L * 1e6, tns, R['hy'])[mv] - hyt[mv]) ** 2)))
e = [rms_lag(L) for L in Ls]; Lh = int(Ls[int(np.argmin(e))])
out['head_lag_ms'] = Lh; out['head_rms_deg'] = [float(np.degrees(min(e))), float(np.degrees(rms_lag(0)))]
print(f'robotd head yaw: state at (truth read time + {Lh} ms) matches the truth best: rms {np.degrees(min(e)):.2f} deg (at 0 ms {np.degrees(rms_lag(0)):.2f}); {mv.sum()} samples with the head turning')
ty = T['yaw']; oy = np.unwrap(R['odom'][:, 2])
def rms_oy(L):
    a = np.interp(tmono + L * 1e6, tns, oy)
    return float(np.sqrt(np.mean((np.diff(a) - np.diff(ty)) ** 2)))
eo = [rms_oy(L) for L in Ls]; Lo = int(Ls[int(np.argmin(eo))]); out['odom_yaw_lag_ms'] = Lo
print(f'robotd odometry yaw: best at + {Lo} ms')
# 2. image yaw steps
F_ = 180 / np.tan(np.radians(22.5))
dpsi, tsim, tm = [], [], []
prev = None
for i in range(len(F['path'])):
    g = cv2.imread(F['path'][i], cv2.IMREAD_GRAYSCALE)
    if prev is not None and abs(F['sim_t'][i] - F['sim_t'][i - 1] - 0.06) < 0.01:
        p0 = cv2.goodFeaturesToTrack(prev, 300, 0.01, 8)
        if p0 is not None and len(p0) > 30:
            p1, s_, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(21, 21), maxLevel=3)
            k = s_[:, 0] == 1
            if k.sum() > 30:
                M, inl = cv2.estimateAffinePartial2D(p0[k], p1[k], ransacReprojThreshold=1.5)
                if M is not None and inl.sum() > 25:
                    dx = M[0, 2] + (M[0, 0] - 1) * 179.5 + M[0, 1] * 319.5   # shift of the image centre
                    dpsi.append(np.arctan(dx / F_)); tsim.append((F['sim_t'][i - 1], F['sim_t'][i])); tm.append((F['stamp_mono'][i - 1], F['stamp_mono'][i]))
    prev = g
dpsi, tsim, tm = np.array(dpsi), np.array(tsim), np.array(tm)
cy = ty + hyt   # true camera yaw (trunk + head joint) at the body reads
ry = oy + R['hy']
def fit(d, src):
    if src == 'truth_sim':
        a, b = np.interp(tsim[:, 0] + d / 1e3, st, cy), np.interp(tsim[:, 1] + d / 1e3, st, cy)
    elif src == 'truth_mono':
        a, b = np.interp(tm[:, 0] + d * 1e6, tmono, cy), np.interp(tm[:, 1] + d * 1e6, tmono, cy)
    else:
        a, b = np.interp(tm[:, 0] + d * 1e6, tns, ry), np.interp(tm[:, 1] + d * 1e6, tns, ry)
    m = np.abs(b - a) > np.radians(1.0)
    x, y = (b - a)[m], dpsi[m]
    return float(np.sqrt(np.mean((y - x) ** 2))), int(m.sum()), float(np.corrcoef(x, y)[0, 1]), float((x @ y) / (x @ x))
for src in ('truth_sim', 'truth_mono', 'robotd'):
    er = [fit(L, src)[0] for L in Ls]; Lc = int(Ls[int(np.argmin(er))])
    rm, nn, cc, sl = fit(Lc, src)
    out[f'img_vs_{src}'] = dict(best_ms=Lc, rms_deg=float(np.degrees(rm)), rms0_deg=float(np.degrees(fit(0, src)[0])), n=nn, corr=cc, slope=sl)
    print(f'image yaw steps vs {src:10s}: best {Lc:+4d} ms, rms {np.degrees(rm):.3f} deg/step (0 ms: {np.degrees(fit(0, src)[0]):.3f}), corr {cc:.3f}, slope {sl:.3f}, n {nn}')
# 3. delivery and pairings
lat = (F['recv_mono'] - F['stamp_mono']) / 1e6
out['frame_latency_ms'] = [float(np.percentile(lat, q)) for q in (5, 50, 95)]
print('frame delivery (receive - render stamp) ms p5/50/95', np.round(out['frame_latency_ms'], 1))
# truth head yaw at a frame: exact where a body read has the same sim time as the render, else interpolated
k = np.searchsorted(st, F['sim_t']); k = np.clip(k, 0, len(st) - 1)
exact = np.abs(st[k] - F['sim_t']) < 1e-3
ht = np.where(exact, hyt[k], np.interp(F['sim_t'], st, hyt))
out['frames_exact_truth'] = int(exact.sum())
sel = {'aligned': robotd_at(R, F['stamp_mono'] + Lh * 1e6), 'newest_at_receive': latest_before(R, F['recv_mono'])}
nl = sel['newest_at_receive']
age = (F['stamp_mono'] - nl['t_ns']) / 1e6
out['newest_state_age_ms'] = [float(np.percentile(age, q)) for q in (5, 50, 95)]
print('newest robotd state at frame receipt: render stamp - state stamp ms p5/50/95', np.round(out['newest_state_age_ms'], 1), '(negative = state newer than the frame)')
for kk, S in sel.items():
    eh = np.degrees(np.abs(S['hy'] - ht))[exact]
    out[f'head_err_deg_{kk}'] = [float(np.percentile(eh, q)) for q in (50, 95, 99)]
    print(f'head yaw error at the frame ({exact.sum()} frames with exact truth), {kk:18s}: p50 {np.percentile(eh, 50):.2f} p95 {np.percentile(eh, 95):.2f} p99 {np.percentile(eh, 99):.2f} deg')
hr = np.abs(np.gradient(np.interp(F['sim_t'], st, hyt), F['sim_t']))
out['head_rate_deg_s_p50_p95'] = [float(np.degrees(np.percentile(hr, 50))), float(np.degrees(np.percentile(hr, 95)))]
print('head yaw rate deg/s p50/p95', np.round(out['head_rate_deg_s_p50_p95'], 1))
json.dump(out, open(f'{RUNS}/{tag}.sync.json', 'w'), indent=1)
