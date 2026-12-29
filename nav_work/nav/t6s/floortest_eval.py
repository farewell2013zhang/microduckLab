"""t6s/floortest_eval.py BEAMS.csv [...]: the ToF floor / drop test against truth (t6s_tofbeams output of TOFDBG runs).
Each down-pointing beam with rf <= 1.0 m (the drop test's range) is labelled by the truth at its expected floor point:
HOLE = inside the stairwell by >= 3 cm, FLOOR = plain floor >= 10 cm from the stairwell and >= 5 cm from any occupied
cell (and its return not from something standing: only beams whose clean return lies within 3 cm of the floor height
count as FLOOR - a chair leg in the way is not floor). Rules compared (clean ranges, and with the twin's TOF_ERR noise
0.03 m sigma, 5 % lost, 3 % random range, 3 draws):
  old : NoFloor if lost, or reached floor depth and r > 1.3 rf + 0.05 (tof.rs before T6s)
  zN  : NoFloor if lost, or the return lies more than N cm below the floor plane (pz < -N cm)
Prints per rule: HOLE beams called NoFloor / Floor / other, FLOOR beams called NoFloor (false drop rate)."""
import sys, math
import numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ = T["occ"].astype(bool); drop = T["drop"].astype(bool); r0 = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r0), int((3.9 - x0) / r0); j0, j1 = int((-2.9 - y0) / r0), int((2.9 - y0) / r0)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
INTO = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) * r0
TO_D = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r0
TO_O = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * r0
rows = []
for f in sys.argv[1:]:
    a = np.genfromtxt(f, delimiter=",", names=True)
    rows.append(a)
A = np.concatenate(rows)
A = A[A["rf"] <= 1.0]
c, s = np.cos(A["tyaw"]), np.sin(A["tyaw"])
wx = A["tx"] + c * A["fx"] - s * A["fy"]; wy = A["ty"] + s * A["fx"] + c * A["fy"]
jj = np.clip(((wy - y0) / r0).astype(int), 0, m.shape[0] - 1); ii = np.clip(((wx - x0) / r0).astype(int), 0, m.shape[1] - 1)
into = INTO[jj, ii]; tod = TO_D[jj, ii]; too = TO_O[jj, ii]
ok = A["ok"] > 0.5
hole = into >= 0.03
floor = (tod >= 0.10) & (too >= 0.05) & ~m[jj, ii] & ok & (np.abs(np.nan_to_num(A["pz"], nan=9)) < 0.03)
print(f"beams rf<=1 m: {len(A)}; HOLE {hole.sum()} (lost {(hole & ~ok).sum()}), FLOOR {floor.sum()}")
hz = A["pz"][hole & ok]
if len(hz): print("HOLE returns pz (m) percentiles 1/5/25/50/75/95:", np.percentile(hz, [1, 5, 25, 50, 75, 95]).round(3).tolist())
fz = A["pz"][floor]
print("FLOOR returns pz (m) percentiles 0.1/1/50/99/99.9:", np.percentile(fz, [0.1, 1, 50, 99, 99.9]).round(4).tolist())
rng = np.random.default_rng(1)
def classify(r, okv, rule):
    above, down, rf = A["above"], A["down"], A["rf"]
    pz = above - r * down
    reached = r * down >= above * 0.85
    if rule == "old":
        nof = ~okv | (okv & reached & (r > rf * 1.3 + 0.05))
        flo = okv & reached & ~nof
    else:
        dz = float(rule[1:]) / 100
        nof = ~okv | (okv & (pz < -dz))
        flo = okv & reached & ~nof
    return nof, flo
for noisy in (False, True):
    for rule in ("old", "z3", "z4", "z5", "z6", "z8"):
        res = []
        for k in range(3 if noisy else 1):
            r = A["r"].copy(); okv = ok.copy()
            if noisy:
                u = rng.random(len(r))
                okv = okv & ~(u < 0.05)
                rnd = (u >= 0.05) & (u < 0.08)
                r = np.where(rnd, 0.1 + 1.9 * rng.random(len(r)), r + 0.03 * rng.standard_normal(len(r)))
                okv = okv | rnd
            nof, flo = classify(r, okv, rule)
            res.append(((nof & hole).sum() / max(hole.sum(), 1), (flo & hole).sum() / max(hole.sum(), 1), (nof & floor).sum() / max(floor.sum(), 1)))
        h_n, h_f, f_n = np.mean(res, axis=0)
        print(f"{'noisy' if noisy else 'clean'} {rule:4s}: HOLE -> NoFloor {100*h_n:5.1f}%  Floor {100*h_f:5.1f}%  | FLOOR -> NoFloor (false drop) {100*f_n:6.3f}%")
