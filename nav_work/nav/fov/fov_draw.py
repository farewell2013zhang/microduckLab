"""fov_draw.py SEED N1 N2 N3: overlay of visible truth model points (fov_geo.py model) on frames, truth pose + mount,
NO per-frame correction. Per frame: original | green = F 434.6 both axes (fovy 45 on the 360 side: 45 x 72.7 deg) |
red = F_h 773 (HALF 13.1 deg, 26.2 deg wide), F_v 434.6. Writes fov_overlay_sSEED.png"""
import sys, numpy as np, cv2, math
SD = sys.argv[1]; NS = [int(x) for x in sys.argv[2:]]
sys.argv = ['fov_geo.py', SD]
g = {'__name__': 'fov_geo_lib'}; exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/fov/fov_geo.py').read(), g)
fr, pose, MP, visible, proj, CAM = g['fr'], g['pose'], g['MP'], g['visible'], g['proj'], g['CAM']
cols = []
for n in NS:
    i = [k for k, (m, w) in enumerate(fr) if m == n][0]
    C, Rw = pose(fr[i][1], 'truth'); im = cv2.imread(f'{CAM}/{n:05d}.jpg')
    rr = np.linalg.norm(MP - C, axis=1); dd = (MP - C) @ Rw
    Q = MP[(dd[:, 0] > 0.05) & (rr > 0.2) & (rr < 8)]; Q = Q[visible(C, Q)]
    panes = [im.copy()]
    for fh, col, lab in ((434.6, (0, 255, 0), 'F 434.6 (45 deg wide)'), (773.0, (0, 0, 255), 'F_h 773 (26 deg wide)')):
        o = (im * 0.6).astype(np.uint8)
        u, v = proj(C, Rw, Q, fh, 434.6)
        for x, y in zip(u, v):
            if 0 <= x < 360 and 0 <= y < 640: cv2.circle(o, (int(x), int(y)), 1, col, -1)
        cv2.putText(o, lab, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        panes.append(o)
    cv2.putText(panes[0], f's{SD} f{n}', (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cols.append(np.hstack(panes + [np.full((640, 6, 3), 255, np.uint8)]))
out = f'/Users/samsung-pc/MicroduckLab/nav_work/nav/fov/fov_overlay_s{SD}.png'
cv2.imwrite(out, np.hstack(cols)); print(out)
