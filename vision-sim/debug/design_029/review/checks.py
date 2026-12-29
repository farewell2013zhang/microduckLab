"""Independent numeric checks for design 029 (review). Pure numpy / math, no networks.

1. Relative velocity at an articulated joint (walking person) in pixels/frame, sim camera.
2. Section 6 item 1 with the 'wide prior' alternative (Cauchy, scale V_max/2): at which relative
   speed does a truly separate pair stop being judged 'same'? And what does a 30-frame sum give?
3. Section 8: connected components of pairwise MAP vs the most likely partition (3 pieces).
4. Chained false merges: P(at least one false 'C' among k cross pairs).
5. SAM 2 automatic-mask point grid spacing at 640x360 (default points_per_side = 32).
"""
import math
import numpy as np
from itertools import product

W, H, FPS, HFOV = 640, 360, 15, 62.0          # track_sim.py
f = (W / 2) / math.tan(math.radians(HFOV / 2))
ell = 3.9                                      # 027a
strip_sep = 2 * (2 + ell / 2)                  # strip centres, one each side of the boundary (sec 6)
print(f"focal {f:.1f} px, fps {FPS}, strip-centre separation {strip_sep:.1f} px")

print("\n1. Joint relative velocity (knee peak ~6 rad/s, hip ~3 rad/s; limb width 0.10 m)")
for name, omega in (("knee", 6.0), ("hip", 3.0), ("elbow swing", 2.0)):
    for Z in (1.0, 2.0, 3.0):
        half = 0.05 * f / Z                    # px from pivot to boundary end
        w = omega / FPS                        # rad/frame
        print(f"  {name:11s} Z={Z} m: boundary half-length {half:5.1f} px, rel. speed at its end "
              f"{w*half:5.2f} px/f, across strips {w*strip_sep:4.2f} px/f")

print("\n2. Same-object t-noise vs 'separate' = Cauchy(0, V_max/2) on the velocity difference")
vmax = math.hypot(W, H)                        # 027a fallback: image diagonal per frame
def t_logpdf(x, s, nu):
    return (math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi) - math.log(s)
            - (nu + 1) / 2 * math.log1p((x / s) ** 2 / nu))
def cauchy_logpdf(x, s):
    return -math.log(math.pi * s) - math.log1p((x / s) ** 2)
for s in (0.1, 0.3, 1.0):
    for nu in (2, 4, 30):
        lo, hi = 0.0, 300.0
        for _ in range(100):
            m = (lo + hi) / 2
            (lo, hi) = (m, hi) if t_logpdf(m, s, nu) > cauchy_logpdf(m, vmax / 2) else (lo, m)
        print(f"  noise scale {s:3.1f} px, nu {nu:2d}: judged 'same' for |dv| < {lo:5.2f} px/frame")
# 30 frames, small object sliding 1 px/frame over a big one, boundary 40 px -> 10 independent points
rng = np.random.default_rng(0)
s, nu, n_pts, T, dv = 0.3, 4, int(40 / ell), 30, 1.0
llr = 0.0
for _ in range(T):
    x = dv + s * rng.standard_t(nu, n_pts)
    llr += sum(t_logpdf(xi, s, nu) - cauchy_logpdf(xi, vmax / 2) for xi in x)
print(f"  truly separate, |dv| = {dv} px/f, s={s}, nu={nu}, {n_pts} pts x {T} frames: "
      f"sum log LR(same:sep) = {llr:+.0f}  (positive = 'same object')")

print("\n3. Pairwise MAP components vs best partition, log-odds(C): AB +0.5, BC +0.5, AC -5")
lo_ = {("A", "B"): 0.5, ("B", "C"): 0.5, ("A", "C"): -5.0}
parts = [[{"A", "B", "C"}], [{"A", "B"}, {"C"}], [{"A"}, {"B", "C"}], [{"A", "C"}, {"B"}], [{"A"}, {"B"}, {"C"}]]
for p in parts:
    score = sum(v for (a, b), v in lo_.items() if any(a in g and b in g for g in p))
    print(f"  {'|'.join(''.join(sorted(g)) for g in p):8s} score {score:+.1f}")
print("  components of MAP-C edges (AB, BC) -> ABC, which scores -4.0")

print("\n4. P(false merge) = 1-(1-p)^k for k cross pairs between target and a neighbour")
for p in (0.01, 0.05, 0.2):
    print("  p=%.2f: " % p + ", ".join(f"k={k}: {1-(1-p)**k:.2f}" for k in (1, 5, 20, 50)))

print("\n5. SAM 2 AMG default grid (points_per_side=32) on 640x360")
print(f"  spacing {W/32:.1f} px horizontally, {H/32:.2f} px vertically; "
      f"an object narrower than ~{W/32:.0f} px can fall between prompts")
