"""Calibration (truth used, declared): how far a piece of the object moves from the mask's motion at its place
(parallax, rotation over the object's size, flow error). Per object piece (>50 % target): dev = |its fitted
translation - the mask motion there|, with the fit's own noise s_f^2 / n_eff per axis. ML fit of SIGMA_DEV for
dev ~ Rayleigh(sqrt(SIGMA_DEV^2 + s_f^2/n_eff)) mixed with an outlier share uniform over the disc of radius
max(dev). CAL lines with dev=, neff=, sf= from complete_v3.py --calib.

  python debug/design_033/motion_dev.py debug/design_033/calib_motion.txt
"""
import re
import sys

import numpy as np

dv, nv = [], []
for l in open(sys.argv[1]):
    if not l.startswith('CAL') or float(l.split()[4]) <= 0.5:
        continue
    g = {k: float(v) for k, v in re.findall(r'(\w+)=([-+.\deinaf]+)', l)}
    if 'dev' in g:
        dv.append(g['dev'])
        nv.append(g['sf'] ** 2 / g['neff'])
dv, nv = np.array(dv), np.array(nv)
R = dv.max() + 1e-9
best = None
for sd in np.geomspace(0.01, 20, 400):
    for eps in [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]:
        v = sd ** 2 + nv
        ll = np.log((1 - eps) * dv / v * np.exp(-dv ** 2 / (2 * v)) + eps * 2 * dv / R ** 2 + 1e-300).sum()
        if best is None or ll > best[0]:
            best = (ll, sd, eps)
print(f'object pieces {len(dv)}; dev quantiles 50/90/99 %: {np.quantile(dv, [.5, .9, .99]).round(2)}')
print(f'SIGMA_DEV = {best[1]:.3f}   (outlier share {best[2]})')
