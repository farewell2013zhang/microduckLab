"""corr_diag.py SEED i: at the true pose, draw the window frames of anchor index i: visible map corners within 5 m
(magenta tick + range text; filled if an image edge within TOL and range ok), image vertical edges (green, with coarse range)"""
import sys, os, math, numpy as np, cv2
MYARGS = sys.argv[:]
sys.argv = [MYARGS[0], MYARGS[1]]
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/corr.py').read().split('\nrng = np.random')[0]
exec(src)
i = int(MYARGS[2]); idx = [i - WS * k for k in range(NW)][::-1]; outs = []
for k in idx:
    C_, R_ = pose(fr[k][1] - LAT, 'truth'); im = cv2.imread(f'{CAM}/{fr[k][0]:05d}.jpg'); vis = im.copy()
    h = math.degrees(math.atan2(R_[1, 0], R_[0, 0]))
    IE = image_edges(im, R_)
    for e in IE:
        dd_ = pix_dir(R_, np.array([e[5]]), np.array([float(e[2])]))[0]
        rg = C_[2] / -dd_[2] * math.hypot(dd_[0], dd_[1]) if dd_[2] < -0.02 and e[2] < 630 else np.nan
        cv2.line(vis, (int(e[5]), e[1]), (int(e[5]), e[2]), (0, 255, 0), 2)
        cv2.putText(vis, f'{rg:.1f}', (int(e[5]) + 2, e[2] + 12), 0, 0.35, (0, 255, 0), 1)
    v = visible(C_, MV); dv = MV - C_[:2]; rel = wrap(np.degrees(np.arctan2(dv[:, 1], dv[:, 0])) - h); rp = np.hypot(dv[:, 0], dv[:, 1])
    for m in np.where(v & (np.abs(rel) < HF))[0]:
        dd = np.array([math.cos(math.radians(rel[m] + h)), math.sin(math.radians(rel[m] + h)), 0.0]) @ R_
        u = int(CX - F * dd[1] / dd[0])
        uv, f_ = project(C_, R_, np.array([[MV[m, 0], MV[m, 1], 0.0]]))
        cv2.line(vis, (u, 0), (u, 25), (255, 0, 255), 2); cv2.putText(vis, f'{rp[m]:.1f}', (u - 8, 38 + 12 * (m % 3)), 0, 0.35, (255, 0, 255), 1)
        if f_[0]:
            cv2.circle(vis, (int(uv[0, 0]), int(uv[0, 1])), 4, (255, 0, 255), 1)
    outs.append(vis)
cv2.imwrite(f'corr_diag_s{ARGV[1]}_f{fr[i][0]}.jpg', np.hstack(outs))
