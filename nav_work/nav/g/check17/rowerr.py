import sys, math; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
from ye_rust import *
tot = [0, 0, 0, 0]
for run in sys.argv[1:]:
    T, RAW, TRU, cam = load(run)
    res = []
    for t, s4, c4, w in cam:
        if w < 2 or math.hypot(s4, c4) / w < 0.3: continue
        tr = interp(T, TRU, t)
        if tr is None: continue
        res.append((t, math.atan2(s4, c4) / 4 + tr))
    c = math.atan2(sum(math.sin(4 * x) for _, x in res), sum(math.cos(4 * x) for _, x in res)) / 4
    e = [(t, math.degrees(wrap(x - c, Q))) for t, x in res]
    n = len(e); a = [abs(x) for _, x in e]
    tot[0] += n; tot[1] += sum(x > 5 for x in a); tot[2] += sum(x > 10 for x in a); tot[3] += sum(x > 20 for x in a)
    # anchor rows actually used in start spin by the rust rule
    ks, pairs, info = est(T, RAW, cam, TRU=TRU)
    anchors = sorted(set(round(x[1], 2) for x in info if x[0] < 40))
    em = dict((round(t, 2), x) for t, x in e)
    print(f"{run}: >10deg {sum(x>10 for x in a)/n*100:.1f}%  >20deg {sum(x>20 for x in a)/n*100:.1f}%; start-spin anchors(<40s) err: " + " ".join(f"{t}:{em.get(t, float('nan')):+.1f}" for t in anchors[:8]))
print("total rows", tot[0], ">5 %.1f%% >10 %.1f%% >20 %.1f%%" % tuple(100 * x / tot[0] for x in tot[1:]))
