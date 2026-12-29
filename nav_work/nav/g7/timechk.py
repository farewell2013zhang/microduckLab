"""timechk.py SEED: per frame best time shift of the pose (truth) vs the truth map's vertical-edge bearings; median
bearing error at shift 0 and at the best shift (is the frame timing right? 2026-11-28)"""
import sys, os, numpy as np, math, cv2
MY = sys.argv[:]; sys.argv = ['vert.py', MY[1]]
exec(open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/vert.py').read().split('\ndraw = [int(x)')[0])
DTS = np.arange(-0.10, 0.101, 0.01); best = []; base = []; bestv = []
for i in range(20, len(fr), int(os.environ.get('STEP', '50'))):
    n, w = fr[i]
    C0, R0 = pose(w - LAT, 'truth'); IE = image_edges(cv2.imread(f'{CAM}/{n:05d}.jpg'), R0)
    h0 = math.degrees(math.atan2(R0[1, 0], R0[0, 0])); rel = [wrap(e[0] - h0) for e in IE]
    if len(IE) < 2: continue
    sc = []
    for dt in DTS:
        C, Rw = pose(w - LAT + dt, 'truth'); h = math.degrees(math.atan2(Rw[1, 0], Rw[0, 0]))
        d = [min((wrap(r + h - m[0]) for r in rel), key=abs) for m in map_edges(C, Rw)]
        d = np.array([x for x in d if abs(x) < 3])
        sc.append(np.median(np.abs(d)) if len(d) >= 2 else 9)
    sc = np.array(sc); k = int(np.argmin(sc)); best.append(DTS[k]); base.append(sc[10]); bestv.append(sc[k])
best = np.array(best); base = np.array(base); bestv = np.array(bestv); g = base < 9
print('frames', g.sum(), 'LAT', LAT, 'best dt pct 10/25/50/75/90', np.percentile(best[g], [10, 25, 50, 75, 90]).round(3))
print('median |diff| at dt=0', np.median(base[g]).round(3), 'at best dt', np.median(bestv[g]).round(3))
