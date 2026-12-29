import sys, math, random; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
from ye_rust import load
import robust, adv
for run in ["y1_s8L3", "a1_s8L3", "vy1_s8L3", "t2_s8L3", "c3_s10L3", "v3_s11L3"]:
    T, RAW0, TRU, cam0 = load(run)
    k0 = sum(abs(RAW0[i+1]-RAW0[i]) for i in range(len(RAW0)-1)) / sum(abs(TRU[i+1]-TRU[i]) for i in range(len(TRU)-1)) - 1
    out = []
    for dw in (9, 1.0, 0.6, 0.4):
        for lag in (0, 0.03, 0.1):
            for kt in (k0, 0.05):
                RAW = [x * (1 + kt) / (1 + k0) for x in RAW0]
                cam = [(r[0] + lag,) + r[1:] for r in cam0]
                cam = adv.__dict__.get('rot') and cam
                # bad start anchor +20
                for i, r in enumerate(cam):
                    if r[3] >= 2 and math.hypot(r[1], r[2]) / r[3] >= 0.3: cam[i] = adv.rot(r, math.radians(20)); break
                ks, _, _ = robust.est(T, RAW, cam, dw=dw)
                mx, h60, _ = adv.drift(T, RAW, TRU, ks)
                out.append(f"dw{dw} lag{lag} k{kt:.2f}: end{ks[-1][1]:+.3f} mx{mx:.0f} d60{h60:+.0f}")
    print("==", run, f"native {k0:+.3f}"); print("\n".join("   " + o for o in out))
