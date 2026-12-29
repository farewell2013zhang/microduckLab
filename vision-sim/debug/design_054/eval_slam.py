"""eval_slam.py RUN.jsonl [OUT.png]: score the house map vnav-twin built with SLAM=1 (design 054 step B).

The house frame is the (drifted) odometry at node 0; node 0's true pose ties it to the world. For every node:
position / heading error of (a) the drifted odometry alone, (b) the online estimate when the node was made,
(c) the final estimate after all loop closures. Map: every obstacle cell of OUT.slam.grid placed in the world,
distance to the nearest true obstacle (1 cm truth map). Drawing: truth obstacles grey, map obstacles green
(within 7.5 cm of a true obstacle) or red, map drops magenta; nodes: truth black, final estimate blue, odometry
orange (lines join each node's three); loop edges cyan."""
import json, sys
import numpy as np, cv2
from pathlib import Path

H = Path(__file__).parent
T = np.load(H.parent / "design_053" / "truth_map.npz")
occ, drop, res, x0, y0 = T["occ"], T["drop"], float(T["res"]), float(T["x0"]), float(T["y0"])
run = sys.argv[1]
S = json.load(open(run + ".slam.json"))
N = S["nodes"]


def tf(p, q):  # p o q
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([p[0] + c * q[0] - s * q[1], p[1] + s * q[0] + c * q[1], p[2] + q[2]])


def inv(p):
    c, s = np.cos(p[2]), np.sin(p[2])
    return np.array([-c * p[0] - s * p[1], s * p[0] - c * p[1], -p[2]])


H2W = tf(np.array(N[0]["truth"]), inv(np.array(N[0]["pose"])))  # house -> world
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def errs(key):
    e = [(np.hypot(*(tf(H2W, n[key])[:2] - np.array(n["truth"][:2]))), abs(wrap(tf(H2W, n[key])[2] - n["truth"][2]))) for n in N if n["truth"]]
    e = np.array(e)
    return e[:, 0], np.degrees(e[:, 1])


out = {}
for key, name in (("odom", "odometry only"),) + ((("fe", "front end only"),) if "fe" in N[0] else ()) + (("online", "online"), ("pose", "final")):
    p, h = errs(key)
    out[key] = p
    print(f"  {name:14s} position error mean {100 * p.mean():5.1f} cm  max {100 * p.max():5.1f} cm   heading mean {h.mean():4.1f} max {h.max():4.1f} deg")
# local consistency: nodes within 2.5 m of each other (truth) - their relative pose, as route planning uses it
pairs = [(a, b) for a in range(len(N)) for b in range(a + 1, len(N)) if N[a]["truth"] and N[b]["truth"] and np.hypot(N[a]["truth"][0] - N[b]["truth"][0], N[a]["truth"][1] - N[b]["truth"][1]) < 2.5]
for key, name in (("odom", "odometry only"),) + ((("fe", "front end only"),) if "fe" in N[0] else ()) + (("pose", "final"),):
    e = []
    for a, b2 in pairs:
        t = tf(inv(np.array(N[a]["truth"])), N[b2]["truth"])
        q = tf(inv(np.array(N[a][key])), N[b2][key])
        e.append((np.hypot(*(t[:2] - q[:2])), abs(wrap(t[2] - q[2]))))
    e = np.array(e)
    print(f"  local ({len(pairs)} pairs < 2.5 m) {name:14s} relative error mean {100 * e[:, 0].mean():5.1f} cm  p90 {100 * np.percentile(e[:, 0], 90):5.1f} cm  heading mean {np.degrees(e[:, 1]).mean():4.1f} deg")
M = S["matches"]
acc = [m for m in M if m["accepted"]]
print(f"  nodes {len(N)}, matches tried {len(M)}, accepted {len(acc)}; match time median {np.median([m['us'] for m in M]) / 1e3 if M else 0:.1f} ms max {max([m['us'] for m in M], default=0) / 1e3:.1f} ms; "
      f"slam per frame median {S['slam_us_median']:.0f} us max {S['slam_us_max'] / 1e3:.1f} ms")
# per match: where the node SHOULD be, given the old node's estimate and the true relative pose
right = wrong = 0
verdict = {}
for m in M:
    tc, tn = N[m["node"]]["truth"], N[m["near"]]["truth"]
    want = tf(m["near_pose"], tf(inv(np.array(tn)), tc))
    pb = np.array(m["pose_before"])
    pa = pb + np.array(m["shift"])
    eb = (100 * np.hypot(*(pb[:2] - want[:2])), np.degrees(abs(wrap(pb[2] - want[2]))))
    ea = (100 * np.hypot(*(pa[:2] - want[:2])), np.degrees(abs(wrap(pa[2] - want[2]))))
    good = ea[0] < 10 and ea[1] < 3
    verdict[(m["near"], m["node"])] = good
    if m["accepted"]:
        right += good
        wrong += not good
    print(f"    node {m['node']:3d} near {m['near']:3d} pts {m['pts']:4d}/{m.get('floor_pts', 0):3d} best {m['best']:.2f} second {(m['second'] if m['second'] is not None else float('-inf')):.2f} "
          f"error before {eb[0]:4.0f} cm {eb[1]:4.1f} deg -> match {ea[0]:4.0f} cm {ea[1]:4.1f} deg {'(right)' if good else '(WRONG)':8s} {'ACCEPT' if m['accepted'] else ''}")
print(f"  accepted matches: right {right}, wrong {wrong} (right = within 10 cm and 3 deg of the true relative pose)")
kept = {(e["a"], e["b"]) for e in S["edges"] if e["loop"]}
for a_, b_, c2 in S.get("dropped", []):
    print(f"  loop {a_}-{b_} dropped by the consistency check (chi2 {c2:.1f}); the match was {'right' if verdict.get((a_, b_)) else 'WRONG'}")
print(f"  loop edges kept in the final graph: {len(kept)}, of them wrong: {sum(not verdict.get(k, True) for k in kept)}")

# map
b = open(run + ".slam.grid", "rb").read()
nl = b.index(b"\n")
hd = json.loads(b[:nl])
g = np.frombuffer(b[nl + 1:], np.uint8).reshape(hd["h"], hd["w"])
jj, ii = np.nonzero(g == 1)
hx, hy = hd["x0"] + (ii + 0.5) * hd["res"], hd["y0"] + (jj + 0.5) * hd["res"]
c, s = np.cos(H2W[2]), np.sin(H2W[2])
wx, wy = H2W[0] + c * hx - s * hy, H2W[1] + s * hx + c * hy
dt = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * res
ci, cj = ((wx - x0) / res).astype(int), ((wy - y0) / res).astype(int)
ok = (ci >= 0) & (cj >= 0) & (ci < occ.shape[1]) & (cj < occ.shape[0])
d = np.full(len(wx), 9.0)
d[ok] = dt[cj[ok], ci[ok]]
# a 5 cm map cell is "on" a true obstacle if its centre is within half a cell diagonal (3.5 cm) + tolerance
print(f"  map obstacle cells {len(d)}: within 5 cm of a true obstacle {100 * (d < 0.05).mean():.0f}%, within 10 cm {100 * (d < 0.10).mean():.0f}%, median {100 * np.median(d):.1f} cm")

if len(sys.argv) > 2:
    P = 2  # px per cm
    img = np.full(occ.shape + (3,), 255, np.uint8)
    img[occ] = (190, 190, 190)
    img[drop] = (210, 210, 245)
    img = cv2.resize(img, None, fx=P, fy=P, interpolation=cv2.INTER_NEAREST)
    px = lambda x, y: (int((x - x0) / res * P), int((y - y0) / res * P))
    for x, y, dd in zip(wx, wy, d):
        cv2.rectangle(img, (px(x - 0.025, y - 0.025)), (px(x + 0.025, y + 0.025)), (0, 170, 0) if dd < 0.075 else (0, 0, 230), -1)
    jj, ii = np.nonzero(g == 2)
    hx2, hy2 = hd["x0"] + (ii + 0.5) * hd["res"], hd["y0"] + (jj + 0.5) * hd["res"]
    for x, y in zip(H2W[0] + c * hx2 - s * hy2, H2W[1] + s * hx2 + c * hy2):
        cv2.rectangle(img, (px(x - 0.025, y - 0.025)), (px(x + 0.025, y + 0.025)), (200, 0, 200), -1)
    for e in S["edges"]:
        if e["loop"]:
            a_, b_ = tf(H2W, N[e["a"]]["pose"]), tf(H2W, N[e["b"]]["pose"])
            cv2.line(img, px(*a_[:2]), px(*b_[:2]), (230, 200, 0), 2)
    for n in N:
        if not n["truth"]:
            continue
        t, f, o = n["truth"], tf(H2W, n["pose"]), tf(H2W, n["odom"])
        cv2.line(img, px(*t[:2]), px(*f[:2]), (200, 80, 0), 1)
        cv2.line(img, px(*t[:2]), px(*o[:2]), (0, 140, 255), 1)
        cv2.circle(img, px(*o[:2]), 5, (0, 140, 255), -1)
        cv2.circle(img, px(*f[:2]), 5, (200, 80, 0), -1)
        cv2.circle(img, px(*t[:2]), 4, (0, 0, 0), -1)
    img = img[::-1].copy()
    cv2.putText(img, f"{Path(run).name} drift {S['drift']}  black truth / blue final / orange odometry; map green ok, red off", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.imwrite(sys.argv[2], img)
    print(" ", sys.argv[2])
