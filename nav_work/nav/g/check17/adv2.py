import sys, math; sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check17")
from ye_rust import *; from adv import rot, drift
def anch(cam, d, nth=0):
    cam = list(cam); n = 0
    for i, r in enumerate(cam):
        if r[3] >= 2 and math.hypot(r[1], r[2]) / r[3] >= 0.3:
            if n == nth: cam[i] = rot(r, math.radians(d)); break
            n += 1
    return cam
if __name__ == "__main__":
  for run in sys.argv[1:]:
      T, RAW0, TRU, cam0 = load(run)
      k0 = sum(abs(RAW0[i+1]-RAW0[i]) for i in range(len(RAW0)-1)) / sum(abs(TRU[i+1]-TRU[i]) for i in range(len(TRU)-1)) - 1
      for kt in (0.0, 0.05, -0.05, 0.08):
          RAW = [x * (1 + kt) / (1 + k0) for x in RAW0]
          for d in (0, 10, -10, 20, -20, 30, -30, 40):
              ks, pairs, _ = est(T, RAW, anch(cam0, d))
              kk = [k for t, k in ks]; mx, h60, _ = drift(T, RAW, TRU, ks)
              t_ok = next((t for t, k in reversed(ks) if abs(k - kt) > 0.015), None)
              print(f"{run} ktrue {kt:+.2f} anchor {d:+3d}: kmin {min(kk):+.3f} kmax {max(kk):+.3f} end {kk[-1]:+.3f} last |k-ktrue|>0.015 at t={t_ok} drift@60 {h60:+5.1f} max {mx:4.1f}")
