import sys, math, random; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
import ye_rust; from ye_rust import *; from adv import rot, drift; from adv2 import anch
cases = [("c3_s10L3", -0.05, -30), ("c3_s10L3", 0.08, -20), ("t2_s8L3", 0.0, 40), ("vn1_s8L3", 0.08, -20), ("t2_s8L3", 0.0, 20), ("t2_s8L3", 0.0, 0), ("y1_s8L3", None, 0), ("c3_s13L3", 0.05, 0)]
for cap in (1e9, 420, 360):
    ye_rust.MAXD = cap
    for r, kt, d in cases:
        T, RAW0, TRU, cam0 = load(r)
        k0 = sum(abs(RAW0[i+1]-RAW0[i]) for i in range(len(RAW0)-1)) / sum(abs(TRU[i+1]-TRU[i]) for i in range(len(TRU)-1)) - 1
        kt2 = k0 if kt is None else kt
        RAW = [x * (1 + kt2) / (1 + k0) for x in RAW0]
        ks, pairs, _ = ye_rust.est(T, RAW, anch(cam0, d))
        kk = [k for t, k in ks]; mx, h60, _ = drift(T, RAW, TRU, ks)
        print(f"cap {cap:5.0f} {r} kt {kt2:+.3f} anchor {d:+d}: k range [{min(kk):+.3f},{max(kk):+.3f}] end {kk[-1]:+.3f} first k!=0 t={next((t for t,k in ks if k!=0),None)} drift@60 {h60:+.1f} max {mx:.1f}")
