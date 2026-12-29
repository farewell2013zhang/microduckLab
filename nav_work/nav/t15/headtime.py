"""t15/headtime.py TAG: robotd head-yaw reading at the frame (stamp_mono + lag, as tw/rb poses) vs the truth head-yaw joint at
the render sim time: error, its relation to head rate (timing) and robotd sample spacing."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/t13b', f'{N}/t7'): sys.path.insert(0, p)
import twinio
from load import robotd_at
tag = sys.argv[1]; runs = twinio.runs_of(tag)
D = twinio.load(tag, runs); R, T, F = D['R'], D['T'], D['F']
sy = json.load(open(f'{runs}/{tag}.sync.json'))
o = np.argsort(T['st']); st, hyt = T['st'][o], T['hy_true'][o]
ht = np.interp(F['sim_t'], st, hyt)
hr = np.interp(F['stamp_mono'] + sy['head_lag_ms'] * 1e6, R['t_ns'].astype(float), R['hy'])
rate = np.gradient(ht, F['sim_t'])
e = hr - ht
ok = np.r_[False, np.abs(np.diff(F['sim_t']) - 0.06) < 0.01]
de = np.diff(e)[ok[1:]]; dt_rate = rate[1:][ok[1:]]
fast = np.abs(rate) > np.radians(40)
print(f'{tag}: frames {len(e)}; head-yaw abs err deg med {np.degrees(np.median(np.abs(e))):.2f} (head >40 deg/s: med {np.degrees(np.median(np.abs(e[fast]))):.2f}, n {fast.sum()})')
k = np.abs(rate) > np.radians(20)
tau = e[k] / rate[k]
print(f'  implied timing err (err/rate, |rate|>20 deg/s) ms: p10 {1e3*np.percentile(tau,10):.0f} p50 {1e3*np.median(tau):.0f} p90 {1e3*np.percentile(tau,90):.0f}; corr(err, rate) {np.corrcoef(e, rate)[0,1]:.2f}')
# fit e = a*rate + b; residual
A = np.stack([rate, np.ones_like(rate)], 1); c = np.linalg.lstsq(A, e, rcond=None)[0]
print(f'  const lag fit {1e3*c[0]:.1f} ms; err sd {np.degrees(e.std()):.2f} -> after const-lag {np.degrees((e - A@c).std()):.2f} deg (fast {np.degrees((e - A@c)[fast].std()):.2f})')
print(f'  step (frame-to-frame) head-yaw err sd deg {np.degrees(de.std()):.2f}; fast steps {np.degrees(de[np.abs(dt_rate)>np.radians(40)].std()):.2f}')
# robotd sample age at the frame
tr = R['t_ns'].astype(float); q = F['stamp_mono'] + sy['head_lag_ms'] * 1e6
k2 = np.searchsorted(tr, q) ; gap = (tr[np.clip(k2, 0, len(tr)-1)] - tr[np.clip(k2-1, 0, len(tr)-1)]) / 1e6
print(f'  robotd gap around frame ms p50 {np.median(gap):.0f} p90 {np.percentile(gap,90):.0f}; |err| fast by gap<36 {np.degrees(np.median(np.abs(e[fast & (gap<36)]))):.2f} vs >=36 {np.degrees(np.median(np.abs(e[fast & (gap>=36)]))):.2f}')
# sim time vs mono at the frames: residual of the linear map (the twin not real time)
r = F['sim_t'] - D['mono2sim'](F['stamp_mono'])
print(f'  frame sim_t - lin(stamp_mono) ms p5/50/95 {np.round(1e3*np.percentile(r,[5,50,95]),1)}; robotd reads: truth st - lin(mono) p5/95 {np.round(np.percentile(T["fit_res_ms"],[5,95]),1)}')
