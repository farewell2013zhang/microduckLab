"""Adversarial replays of the Rust YAW_SCALE_EST rule. Metric: k end, k range after 40 s, and corrected-odometry heading
drift vs truth (deg; open loop, i.e. what SLAM would have to absorb), max over run and at 60 s."""
import sys, math, random; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
from ye_rust import *
def rot(row, d):
    t, s4, c4, w = row; a = math.atan2(s4, c4) + 4 * d; r = math.hypot(s4, c4)
    return (t, r * math.sin(a), r * math.cos(a), w)
def drift(T, RAW, TRU, ks):
    import bisect
    kt = [x[0] for x in ks]; h = 0.0; mx = 0.0; h60 = 0.0
    for i in range(1, len(T)):
        j = bisect.bisect_right(kt, T[i]) - 1; k = ks[j][1] if j >= 0 else 0.0
        h += (RAW[i] - RAW[i-1]) / (1 + k) - (TRU[i] - TRU[i-1]); mx = max(mx, abs(h))
        if T[i] <= 60: h60 = h
    return math.degrees(mx), math.degrees(h60), math.degrees(h)
def run_case(T, RAW, TRU, cam, ktrue):
    ks, pairs, _ = est(T, RAW, cam)
    late = [k for t, k in ks if t > 40] or [0]
    mx, h60, hend = drift(T, RAW, TRU, ks)
    return ks[-1][1], min(late), max(late), mx, h60
if __name__ == "__main__":
    runs = sys.argv[1:]
    cases = ["base", "k+0.05", "k-0.05", "k+0.08", "k+0.10", "out5_5%", "out10_5%", "out20_5%", "drop30%", "drop60%",
             "anchor+5", "anchor+10", "anchor+20", "anchor-20", "nonMH20_10s", "lag+0.1", "lag+0.3", "lag-0.3", "k+0.05&out10_5%"]
    seeds = range(5)
    for run in runs:
        T, RAW0, TRU, cam0 = load(run)
        k0 = (sum(abs(RAW0[i+1]-RAW0[i]) for i in range(len(RAW0)-1)) / sum(abs(TRU[i+1]-TRU[i]) for i in range(len(TRU)-1))) - 1
        print(f"== {run} (native k {k0:+.4f})   case: k_end [min,max after 40s] | max heading drift deg, drift@60s   (seeds 0-4 where random)")
        for c in cases:
            res = []
            for sd in (seeds if any(x in c for x in ("out", "drop")) else [0]):
                rng = random.Random(sd); RAW = RAW0; cam = list(cam0); kt = k0
                for part in c.split("&"):
                    if part.startswith("k"):
                        kt = float(part[1:]); RAW = [x * (1 + kt) / (1 + k0) for x in RAW0]
                    elif part.startswith("out"):
                        a, p = part[3:].split("_"); a = float(a); p = float(p[:-1]) / 100
                        cam = [rot(r, math.radians(a) * rng.choice((-1, 1))) if rng.random() < p else r for r in cam]
                    elif part.startswith("drop"):
                        p = float(part[4:-1]) / 100; cam = [r for r in cam if rng.random() >= p]
                    elif part.startswith("anchor"):
                        # perturb the first valid row (the start-spin anchor) and its next 1 row
                        d = math.radians(float(part[6:])); n = 0
                        for i, r in enumerate(cam):
                            if r[3] >= 2 and math.hypot(r[1], r[2]) / r[3] >= 0.3:
                                cam[i] = rot(r, d); break
                    elif part.startswith("nonMH"):
                        # every row in 30-40 s gets +20 deg (a run of non-Manhattan walls)
                        cam = [rot(r, math.radians(20)) if 30 <= r[0] < 40 else r for r in cam]
                    elif part.startswith("lag"):
                        d = float(part[3:]); cam = [(r[0] + d,) + r[1:] for r in cam]
                res.append(run_case(T, RAW, TRU, cam, kt))
            s = "  ".join(f"{a:+.3f}[{b:+.3f},{c_:+.3f}]|{d:4.1f},{e:+5.1f}" for a, b, c_, d, e in res)
            print(f"  {c:16s} ktrue {kt:+.3f}: {s}")
