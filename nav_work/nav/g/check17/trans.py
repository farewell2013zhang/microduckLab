import sys, math; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
from ye_rust import *
for run in sys.argv[1:]:
    T, RAW, TRU, cam = load(run)
    ks, pairs, info = est(T, RAW, cam, TRU=TRU)
    prev = None
    ch = [(t, k) for t, k in ks if (prev := (prev, k))[0] != k]
    out = []; p = None
    for t, k in ks:
        if k != p: out.append(f"{t:.1f}:{k:+.4f}"); p = k
    print(run, "changes", len(out), " ".join(out[:14]))
    for x in info[:12]:
        print("   t %.1f anchor %.1f draw %.0f est %.1f true %.1f pk %+.4f" % x)
