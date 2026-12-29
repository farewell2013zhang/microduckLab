"""eval_nav.py RUN.jsonl MAP.grid H2W_FILE OUT_PREFIX: score a step D run (navigation on the robot's own map, NAV=1).

Per goal: whether the robot believed it reached it, the TRUE distance to the goal at the end (reached = < 0.25 m),
time. Spins (stopped to turn because the MCL spread was large): count and time. Route failures: frames without a
route. Collisions: design_053/score_run.py (the duck's collision box at its true pose against the exact static
footprints). Localisation: eval_mcl.py summary lines. Draws OUT_PREFIX_gNN.png for every goal not reached:
truth map grey, own map dark green, true path black, MCL path blue, planned waypoints orange, goal red."""
import json, subprocess, sys
import numpy as np, cv2
from pathlib import Path

H = Path(__file__).parent
PY = sys.executable
run, mapf, h2wf, outp = sys.argv[1:5]
R = [json.loads(l) for l in open(run)]
hx, hy, hd = [float(v) for v in open(h2wf).read().split(",")]
H2W = np.array([hx, hy, np.radians(hd)])


def tf(p, q):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([p[0] + c * q[0] - s * q[1], p[1] + s * q[0] + c * q[1], p[2] + q[2]])


dt = np.median(np.diff([r["t"] for r in R]))
goals = sorted({r["goal"] for r in R})
rows, bad = [], []
for g in goals:
    rs = [r for r in R if r["goal"] == g]
    d = np.hypot(rs[-1]["truth"][0] - rs[-1]["goal_w"][0], rs[-1]["truth"][1] - rs[-1]["goal_w"][1])
    said = rs[-1]["mode"] == "Reached"
    ok = d < 0.25
    nav = [r["nav"] for r in rs if r.get("nav")]
    spins = sum(1 for a, b in zip(nav, nav[1:]) if b["spin"] and not a["spin"])
    rows.append((g, said, ok, d, rs[-1]["t"] - rs[0]["t"], spins, sum(n["spin"] for n in nav) * dt, sum(not n["planned"] for n in nav)))
    if not ok:
        bad.append(g)
n_ok = sum(r[2] for r in rows)
print(f"  goals reached (true distance < 0.25 m): {n_ok}/{len(rows)}; believed reached but > 0.25 m away: {sum(r[1] and not r[2] for r in rows)}")
print(f"  spins {sum(r[5] for r in rows)} ({sum(r[6] for r in rows):.0f} s); frames without a route {sum(r[7] for r in rows)}")
for g, said, ok, d, t, sp, spt, nr in rows:
    if not ok or said != ok:
        print(f"    goal {g}: {'reached' if ok else 'NOT reached'}, robot said {'reached' if said else 'not'}, true distance {100 * d:.0f} cm, {t:.0f} s, spins {sp}, no-route frames {nr}")
sc = subprocess.run([PY, str(H.parent / "design_053" / "score_run.py"), run], capture_output=True, text=True).stdout
for l in sc.splitlines():
    if "collision events" in l or "static:" in l or "event t=" in l:
        print("  " + l.strip().split(": frames")[-1] if "collision events" in l else "  " + l.strip())
mc = subprocess.run([PY, str(H / "eval_mcl.py"), run, mapf, h2wf, outp], capture_output=True, text=True).stdout
for l in mc.splitlines():
    if any(k in l for k in ("MCL  ", "over 10 cm", "honest", "lost episodes")):
        print("  " + l.strip())

# drawings of the goals not reached
T = np.load(H.parent / "design_053" / "truth_map.npz")
occ, tres, tx0, ty0 = T["occ"], float(T["res"]), float(T["x0"]), float(T["y0"])
b = open(mapf, "rb").read()
nl = b.index(b"\n")
hd_ = json.loads(b[:nl])
gm = np.frombuffer(b[nl + 1:], np.uint8).reshape(hd_["h"], hd_["w"])
jj, ii = np.nonzero(gm == 1)
c, s = np.cos(H2W[2]), np.sin(H2W[2])
mxh, myh = hd_["x0"] + (ii + 0.5) * hd_["res"], hd_["y0"] + (jj + 0.5) * hd_["res"]
mwx, mwy = H2W[0] + c * mxh - s * myh, H2W[1] + s * mxh + c * myh
P = 100  # px per m
for g in bad:
    rs = [r for r in R if r["goal"] == g]
    S_ = (occ.shape[1] * tres * P, occ.shape[0] * tres * P)
    im = np.full((int(S_[1]), int(S_[0]), 3), 255, np.uint8)
    w2p = lambda x, y: (int((x - tx0) * P), int(im.shape[0] - (y - ty0) * P))
    sm = cv2.resize(occ.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)[::-1]
    im[sm > 0] = (200, 200, 200)
    for x, y in zip(mwx, mwy):
        cv2.circle(im, w2p(x, y), 1, (60, 130, 60), -1)
    tp = np.array([w2p(*r["truth"][:2]) for r in rs], np.int32)
    cv2.polylines(im, [tp], False, (0, 0, 0), 1)
    mp = np.array([w2p(*tf(H2W, r["mcl"]["pose"])[:2]) for r in rs if r.get("mcl")], np.int32)
    cv2.polylines(im, [mp], False, (200, 80, 0), 1)
    for r in rs[::15]:
        if r.get("nav") and r["nav"].get("wp_h"):
            w = tf(H2W, [*r["nav"]["wp_h"], 0])
            cv2.circle(im, w2p(w[0], w[1]), 2, (0, 140, 255), -1)
    gw = rs[-1]["goal_w"]
    cv2.circle(im, w2p(*gw), 6, (0, 0, 255), 2)
    cv2.circle(im, tuple(tp[0]), 4, (0, 0, 0), -1)
    cv2.putText(im, f"goal {g}: black true path, blue MCL, orange waypoints, red goal; green own map", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    f = f"{outp}_g{g:02d}.png"
    cv2.imwrite(f, im)
    print(f"  {f}")
