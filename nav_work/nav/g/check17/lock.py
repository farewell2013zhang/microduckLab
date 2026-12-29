import sys, math; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
from ye_rust import *; from adv import drift; from adv2 import anch
run, kt, d = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
T, RAW0, TRU, cam0 = load(run)
k0 = sum(abs(RAW0[i+1]-RAW0[i]) for i in range(len(RAW0)-1)) / sum(abs(TRU[i+1]-TRU[i]) for i in range(len(TRU)-1)) - 1
RAW = [x * (1 + kt) / (1 + k0) for x in RAW0]
ks, pairs, info = est(T, RAW, anch(cam0, d), TRU=TRU)
out = []; p = None
for t, k in ks:
    if k != p: out.append(f"{t:.1f}:{k:+.3f}"); p = k
print("k changes:", " ".join(out[:25]))
late = [x for x in info if x[0] > 100]
wrong = [x for x in late if abs(x[3] - x[4]) > 45]
print(f"pairs after 100s: {len(late)}; with estimated true turn off by >45deg (wrong mod-90 branch): {len(wrong)}")
for x in late[:6]: print("   t %.1f anchor %.1f draw %.0f est %.1f true %.1f pk %+.4f" % x)
