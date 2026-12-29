import sys, math, random; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
from ye_rust import *; from adv import rot, drift
runs = sys.argv[1:]
data = {r: load(r) for r in runs}
def scen(kt, pout, amp, seeds, clear=False):
    bad = 0; n = 0; worst = (0, None); wrongt = []
    for r in runs:
        T, RAW0, TRU, cam0 = data[r]
        k0 = sum(abs(RAW0[i+1]-RAW0[i]) for i in range(len(RAW0)-1)) / sum(abs(TRU[i+1]-TRU[i]) for i in range(len(TRU)-1)) - 1
        RAW = [x * (1 + kt) / (1 + k0) for x in RAW0]
        for sd in seeds:
            rng = random.Random(sd * 1000 + hash(r) % 1000)
            cam = [rot(x, math.radians(amp) * rng.choice((-1, 1))) if rng.random() < pout else x for x in cam0]
            ks, pairs, _ = est(T, RAW, cam, clear=clear)
            # seconds with |k - kt| > 0.02 after 40 s
            tw = 0; pt = None
            for t, k in ks:
                if pt is not None and t > 40 and abs(pk - kt) > 0.02: tw += t - pt
                pt, pk = t, k
            mx, h60, _ = drift(T, RAW, TRU, ks)
            n += 1; wrongt.append(tw)
            if abs(ks[-1][1] - kt) > 0.02: bad += 1
            if tw > worst[0]: worst = (tw, f"{r} seed{sd} end k {ks[-1][1]:+.3f}")
    print(f"kt {kt:+.2f} outliers {pout*100:.0f}% x +-{amp:.0f}deg clear={clear}: runs {n}, end |k-kt|>0.02: {bad}, runs wrong >30 s after 40 s: {sum(x>30 for x in wrongt)}, worst {worst[0]:.0f}s ({worst[1]})")
for kt in (0.0, 0.03, 0.05, -0.05, 0.08):
    scen(kt, 0.0, 0, [0])
    scen(kt, 0.02, 25, range(3))
    scen(kt, 0.05, 15, range(3))
