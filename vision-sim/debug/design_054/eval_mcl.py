"""eval_mcl.py RUN.jsonl MAP.grid H2W_FILE OUT_PREFIX: score the particle filter run (design 054 step C).

H2W_FILE holds "x,y,deg": map (house) frame -> world, fitted once from the map-building run's nodes against truth.
Per frame: MCL estimate (map -> world) against the true pose; also "odometry only" = true start pose plus the
odometry the filter was given (with the injected error). Prints error statistics, error by distance walked,
how often the truth is inside 2x the reported spread, lost episodes, time. Draws OUT_PREFIX_err.png (error over
distance walked), OUT_PREFIX_onN.png (4 frames from the last good one to the first > 30 cm, for the first 3
stretches that went over 30 cm) and OUT_PREFIX_evNN.png for the worst frame of each of the 12 worst stretches with error > 10 cm (ev00 worst):
truth map grey, the map the filter uses (obstacles dark green), particles orange, truth black arrow, estimate blue
arrow, the frame's ToF points drawn from the estimate (blue: obstacle, cyan: floor) and from the truth (black)."""
import json, sys
import numpy as np, cv2
from pathlib import Path

H = Path(__file__).parent
T = np.load(H.parent / "design_053" / "truth_map.npz")
occ, drop, tres, tx0, ty0 = T["occ"], T["drop"], float(T["res"]), float(T["x0"]), float(T["y0"])
run, mapf, h2wf, outp = sys.argv[1:5]
hx, hy, hd = [float(v) for v in open(h2wf).read().split(",")]
H2W = np.array([hx, hy, np.radians(hd)])
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def tf(p, q):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([p[0] + c * q[0] - s * q[1], p[1] + s * q[0] + c * q[1], p[2] + q[2]])


def inv(p):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([-c * p[0] - s * p[1], s * p[0] - c * p[1], -p[2]])


R = [json.loads(l) for l in open(run)]
R = [r for r in R if r.get("mcl")]
tr = np.array([r["truth"] for r in R])
est = np.array([tf(H2W, r["mcl"]["pose"]) for r in R])
do = np.array([r["d_odom"] for r in R])
odo = np.array([tf(tr[0], tf(inv(do[0]), d)) for d in do])
path = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(tr[:, :2], axis=0).T))])
e = np.hypot(*(est[:, :2] - tr[:, :2]).T)
eh = np.degrees(np.abs(wrap(est[:, 2] - tr[:, 2])))
eo = np.hypot(*(odo[:, :2] - tr[:, :2]).T)
eoh = np.degrees(np.abs(wrap(odo[:, 2] - tr[:, 2])))
sig = np.array([r["mcl"]["sig"] for r in R])
us = np.array([r["mcl"]["us"] for r in R])
dt = np.median(np.diff([r["t"] for r in R]))
print(f"  frames {len(R)}, walked {path[-1]:.1f} m, {R[-1]['t'] - R[0]['t']:.0f} s")
print(f"  MCL            position error mean {100 * e.mean():5.1f} cm  p95 {100 * np.percentile(e, 95):5.1f}  max {100 * e.max():5.1f} cm;  heading mean {eh.mean():4.1f} p95 {np.percentile(eh, 95):4.1f} max {eh.max():4.1f} deg")
print(f"  odometry only  position error mean {100 * eo.mean():5.1f} cm  p95 {100 * np.percentile(eo, 95):5.1f}  max {100 * eo.max():5.1f} cm;  heading mean {eoh.mean():4.1f} max {eoh.max():4.1f} deg")
print(f"  MCL time over 10 cm {100 * (e > 0.10).mean():.1f}%, over 20 cm {100 * (e > 0.20).mean():.1f}%")
bins = np.arange(0, path[-1] + 5, 5)
row = []
for a in bins[:-1]:
    k = (path >= a) & (path < a + 5)
    if k.any():
        row.append(f"{a:.0f}-{a + 5:.0f} m: {100 * e[k].mean():.1f}")
print("  MCL error by distance walked (cm):", "; ".join(row))
print(f"  honest spread: truth within 2x reported position spread {100 * (e <= 2 * np.hypot(sig[:, 0], sig[:, 1]) + 1e-9).mean():.0f}% of frames, "
      f"heading within 2x {100 * (np.radians(eh) <= 2 * sig[:, 2] + 1e-9).mean():.0f}%; spread median {100 * np.median(sig[:, 0]):.1f} cm / {np.degrees(np.median(sig[:, 2])):.1f} deg")
# lost: over 30 cm for more than 5 s
lost, run_len, worst_lost = 0, 0, 0
for v in e > 0.30:
    run_len = run_len + 1 if v else 0
    worst_lost = max(worst_lost, run_len)
    lost += run_len == int(5 / dt)
print(f"  lost episodes (> 30 cm for > 5 s): {lost}; longest stretch over 30 cm {worst_lost * dt:.1f} s")
if "expl" in R[-1]["mcl"]:
    up = [r["mcl"] for r in R if r["mcl"]["upd"] and "expl" in r["mcl"]]
    ef = np.array([m["expl_f"] for m in up])
    print(f"  updates with the frame weight lowered {100 * ((ef > 0) & (ef < 1)).mean():.1f}%, skipped (map cannot explain the frame) {100 * (ef == 0).mean():.1f}%")
print(f"  MCL time per frame median {np.median(us):.0f} us, p99 {np.percentile(us, 99):.0f} us, max {us.max():.0f} us; updates {sum(r['mcl']['upd'] for r in R)}, injected particles {sum(r['mcl']['inj'] for r in R)}")

# error plot
Wp, Hp = 1000, 300
img = np.full((Hp, Wp, 3), 255, np.uint8)
ymax = max(0.3, min(1.0, eo.max()))
X = lambda d: int(40 + (Wp - 60) * d / max(path[-1], 1))
Y = lambda v: int(Hp - 30 - (Hp - 50) * min(v, ymax) / ymax)
for lv in (0.1, 0.2, 0.3):
    if lv <= ymax:
        cv2.line(img, (40, Y(lv)), (Wp - 20, Y(lv)), (220, 220, 220), 1)
        cv2.putText(img, f"{int(lv * 100)}", (5, Y(lv) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
for arr_, col in ((eo, (0, 140, 255)), (e, (200, 80, 0))):
    pts = np.array([[X(d), Y(v)] for d, v in zip(path, arr_)], np.int32)
    cv2.polylines(img, [pts], False, col, 1)
cv2.putText(img, f"{Path(run).name}: position error (cm) vs metres walked; blue MCL, orange odometry only", (40, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
cv2.imwrite(outp + "_err.png", img)
print(" ", outp + "_err.png")

# worst frame of every stretch over 10 cm
b = open(mapf, "rb").read()
nl = b.index(b"\n")
hd_ = json.loads(b[:nl])
g = np.frombuffer(b[nl + 1:], np.uint8).reshape(hd_["h"], hd_["w"])
jj, ii = np.nonzero(g == 1)
mx_, my_ = hd_["x0"] + (ii + 0.5) * hd_["res"], hd_["y0"] + (jj + 0.5) * hd_["res"]
c, s = np.cos(H2W[2]), np.sin(H2W[2])
mwx, mwy = H2W[0] + c * mx_ - s * my_, H2W[1] + s * mx_ + c * my_
stretches, cur = [], []
for k, v in enumerate(e > 0.10):
    if v:
        cur.append(k)
    elif cur:
        stretches.append(cur)
        cur = []
if cur:
    stretches.append(cur)
print(f"  stretches over 10 cm: {len(stretches)}")
P, half = 200, 1.5  # px per m, view half size
worst = sorted(stretches, key=lambda st: -max(e[q] for q in st))[:12]  # the 12 worst stretches, worst first
# onset of each stretch that went over 30 cm: last frame under 10 cm, then 3 frames up to the first one over 30 cm
onsets = []
for st in stretches:
    big = [q for q in st if e[q] > 0.30]
    if big:
        k0, k1 = max(st[0] - 1, 0), big[0]
        onsets.append([k0 + (k1 - k0) * i // 3 for i in range(4)])


def draw(k, f, extra=""):
    t = tr[k]
    S = int(2 * half * P)
    im = np.full((S, S, 3), 255, np.uint8)
    w2p = lambda x, y: (int((x - t[0] + half) * P), int(S - (y - t[1] + half) * P))
    j0, j1 = int((t[1] - half - ty0) / tres), int((t[1] + half - ty0) / tres)
    i0, i1 = int((t[0] - half - tx0) / tres), int((t[0] + half - tx0) / tres)
    for jy in range(max(0, j0), min(occ.shape[0], j1)):
        xs = np.nonzero(occ[jy, max(0, i0):min(occ.shape[1], i1)])[0] + max(0, i0)
        for ix in xs:
            cv2.circle(im, w2p(tx0 + (ix + 0.5) * tres, ty0 + (jy + 0.5) * tres), 1, (200, 200, 200), -1)
    near = (np.abs(mwx - t[0]) < half) & (np.abs(mwy - t[1]) < half)
    for x, y in zip(mwx[near], mwy[near]):
        p0, p1 = w2p(x - 0.025, y + 0.025), w2p(x + 0.025, y - 0.025)
        cv2.rectangle(im, p0, p1, (60, 130, 60), 1)
    kp = min(range(len(R)), key=lambda q: abs(q - k) if R[q]["mcl"].get("parts") else 1e9)
    for q in R[kp]["mcl"]["parts"] or []:
        qw = tf(H2W, q)
        cv2.circle(im, w2p(qw[0], qw[1]), 2, (0, 140, 255), -1)
    m = R[k]["mcl"]
    for pose, col_h, col_f in ((est[k], (200, 80, 0), (230, 200, 0)), (tr[k], (0, 0, 0), (120, 120, 120))):
        for key, col in (("zh", col_h), ("zf", col_f)):
            for a in m[key]:
                pw = tf(pose, [a[0], a[1], 0])
                cv2.circle(im, w2p(pw[0], pw[1]), 3, col, -1 if key == "zh" else 1)
    for pose, col in ((tr[k], (0, 0, 0)), (est[k], (200, 80, 0))):
        p0 = w2p(pose[0], pose[1])
        cv2.arrowedLine(im, p0, w2p(pose[0] + 0.2 * np.cos(pose[2]), pose[1] + 0.2 * np.sin(pose[2])), col, 2, tipLength=0.3)
    txt = f"t {R[k]['t']:.1f}s walked {path[k]:.1f} m  err {100 * e[k]:.0f} cm {eh[k]:.1f} deg  spread {100 * m['sig'][0]:.0f} cm {extra}"
    cv2.putText(im, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(f, im)
    print(f"  {f}: {txt}")
    return im


for n, st in enumerate(worst):
    draw(max(st, key=lambda q: e[q]), f"{outp}_ev{n:02d}.png", f"stretch {len(st) * dt:.1f} s")
for n, ks in enumerate(onsets[:3]):
    ims = [draw(k, f"{outp}_on{n}_{i}.png") for i, k in enumerate(ks)]
    cv2.imwrite(f"{outp}_on{n}.png", np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])]))
    print(f"  {outp}_on{n}.png (lost onset {n}, 4 frames)")
