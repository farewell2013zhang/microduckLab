import sys, math; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
from ye_rust import *; from adv import rot
run, mode, d = sys.argv[1], sys.argv[2], float(sys.argv[3])
T, RAW, TRU, cam = load(run); cam = list(cam)
if mode == "anchor":
    for i, r in enumerate(cam):
        if r[3] >= 2 and math.hypot(r[1], r[2]) / r[3] >= 0.3: cam[i] = rot(r, math.radians(d)); break
elif mode == "nonmh":
    cam = [rot(r, math.radians(d)) if 30 <= r[0] < 40 else r for r in cam]
ks, pairs, info = est(T, RAW, cam, TRU=TRU)
out = []; p = None
for t, k in ks:
    if k != p: out.append(f"{t:.1f}:{k:+.4f}"); p = k
print(run, mode, d, " ".join(out[:30]))
for x in info[:6]: print("   t %.1f anchor %.1f draw %.0f est %.1f true %.1f pk %+.4f" % x)
