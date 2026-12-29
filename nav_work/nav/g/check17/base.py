import sys, math; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
from ye_rust import *
runs = sys.argv[1:]
for run in runs:
    T, RAW, TRU, cam = load(run)
    # truth check of phi: phi + true yaw mod 90 const?
    res = []
    for t, s4, c4, w in cam:
        if w < 2 or math.hypot(s4, c4) / w < 0.3: continue
        tr = interp(T, TRU, t)
        if tr is None: continue
        res.append(math.atan2(s4, c4) / 4 + tr)
    c = math.atan2(sum(math.sin(4 * x) for x in res), sum(math.cos(4 * x) for x in res)) / 4
    e = sorted(abs(math.degrees(wrap(x - c, Q))) for x in res)
    n = len(e)
    # raw/true scale overall
    sc = (RAW[-1] - RAW[0]) / (TRU[-1] - TRU[0]) - 1 if abs(TRU[-1]-TRU[0]) > 1 else float('nan')
    tot = sum(abs(TRU[i+1]-TRU[i]) for i in range(len(TRU)-1)); totr = sum(abs(RAW[i+1]-RAW[i]) for i in range(len(RAW)-1))
    ks, pairs, info = est(T, RAW, cam, TRU=TRU)
    ks2, p2, _ = est(T, RAW, cam, clear=True)
    lg = [x for x in info if abs(x[4]) > 0]
    perr = sorted(abs(x[3] - x[4]) for x in info)
    print(f"{run}: rows {n} phiErr med {e[n//2]:.2f} p90 {e[int(.9*n)]:.2f} p99 {e[int(.99*n)]:.2f} max {e[-1]:.1f} >5deg {sum(x>5 for x in e)}; k_true~{totr/tot-1:+.4f}")
    print(f"   rust: k@60 {at(ks,60):+.4f} @150 {at(ks,150):+.4f} @300 {at(ks,300):+.4f} end {ks[-1][1]:+.4f} pairs {len(pairs)} first k!=0 t={next((t for t,k in ks if k!=0),None)}; pair turn err(deg) med {perr[len(perr)//2] if perr else 0:.2f} max {perr[-1] if perr else 0:.1f}; clear-variant end {ks2[-1][1]:+.4f} pairs {len(p2)}")
