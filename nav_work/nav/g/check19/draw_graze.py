"""draw_graze.py RUN K0 K1 KS MAPGOAL OUT.png: left = original situation (world frame, truth): obstacles black, true
path orange (K0..K1), body boxes red at frames KS (last = contact frame, solid red), its front-corner swing circle
(0.1035 m) dashed. Right = the robot's own map MAPGOAL (end-of-goal snapshot, odometry frame): unknown grey, floor white,
clear pale green, obstacle blue, drop magenta; true obstacle outlines moved into the odometry frame with the contact
frame's truth/odom pair (black); odometry path orange; body boxes red; turn_r 0.13 circle (green) around the odom
pose = the zone plan::nearest() checks before an in-place turn."""
import json, sys, math, pickle, numpy as np, cv2
run, k0, k1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); ks = [int(v) for v in sys.argv[4].split(",")]
mg, out = int(sys.argv[5]), sys.argv[6]
REP = sys.argv[7] if len(sys.argv) > 7 else None  # check19 replay prefix (e.g. s13): obstacle cells of the replayed live map at the contact frame
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
SH = [(n, P) for n, P, mv in pickle.load(open("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_shapes.pkl", "rb")) if not mv]
L = open(G + run + ".jsonl").readlines()
R = {k: json.loads(L[k]) for k in range(k0, k1 + 1)}
kc = ks[-1]; rc = R[kc]
BX = [(-0.048, -0.071), (0.075, -0.071), (0.075, 0.071), (-0.048, 0.071)]
half, S = 0.4, 10; n = int(2 * half * 100 * S)
def panel(ctr, pose_key, shapes, mapimg=None, rep=None):
    img = np.full((n, n, 3), 255, np.uint8)
    cx, cy = ctr
    px = lambda x, y: (int(round((x - (cx - half)) * 100 * S)), int(round(((cy + half) - y) * 100 * S)))
    if mapimg is not None:
        m, oi, oj = mapimg
        col = {0: (200, 200, 200), 1: (255, 255, 255), 2: (230, 130, 40), 3: (220, 0, 220), 4: (205, 240, 205)}
        for j in range(200):
            for i in range(200):
                x, y = (i + oi) * 0.05 - 5, (j + oj) * 0.05 - 5
                if abs(x + .025 - cx) < half + .05 and abs(y + .025 - cy) < half + .05:
                    cv2.rectangle(img, px(x, y + .05), px(x + .05, y), col[int(m[j, i])], -1)
                    cv2.rectangle(img, px(x, y + .05), px(x + .05, y), (170, 170, 170), 1)
    for x, y in (rep or []):
        a_, b_ = px(x - .025, y + .025), px(x + .025, y - .025)
        cv2.rectangle(img, a_, b_, (120, 0, 0), 3); cv2.line(img, a_, b_, (120, 0, 0), 2); cv2.line(img, (a_[0], b_[1]), (b_[0], a_[1]), (120, 0, 0), 2)
    for nm, P in shapes:
        pts = np.array([px(*p) for p in P], np.int32)
        if mapimg is None: cv2.fillPoly(img, [pts], (0, 0, 0))
        else: cv2.polylines(img, [pts], True, (0, 0, 0), 2)
    for k in range(k0 + 1, k1 + 1):
        cv2.line(img, px(*R[k - 1][pose_key][:2]), px(*R[k][pose_key][:2]), (0, 150, 255), 2)
    for i, k in enumerate(ks):
        tx, ty, th = R[k][pose_key]; cs, sn = math.cos(th), math.sin(th)
        col = (0, 0, 255) if k == kc else (150, 150, 255)
        cv2.polylines(img, [np.array([px(tx + cs * x - sn * y, ty + sn * x + cs * y) for x, y in BX], np.int32)], True, col, 2)
        cv2.line(img, px(tx, ty), px(tx + .075 * cs, ty + .075 * sn), col, 2)
        cv2.putText(img, str(k), px(tx - .03, ty - .02), 0, .4, col, 1)
    tx, ty, _ = R[ks[0]][pose_key]
    for r, c in ((0.1035, (0, 0, 160)), (0.13, (0, 170, 0))):
        if mapimg is None and r == 0.13: continue
        for a in range(0, 360, 10):
            cv2.ellipse(img, px(tx, ty), (int(r * 100 * S), int(r * 100 * S)), 0, a, a + 5, c, 1)
    cv2.line(img, (10, n - 12), (10 + 10 * S, n - 12), (0, 0, 0), 3); cv2.putText(img, "10 cm", (12, n - 18), 0, .5, (0, 0, 0), 1)
    return img
# left: world
A = panel(rc["truth"][:2], "truth", SH)
hdr = lambda lines: np.vstack([np.full((22 * len(lines) + 6, n, 3), 255, np.uint8)])
def head(img, lines):
    hh = np.full((20 * len(lines) + 8, n, 3), 255, np.uint8)
    for i, t_ in enumerate(lines): cv2.putText(hh, t_, (5, 18 + 20 * i), 0, .48, (0, 0, 0), 1)
    return np.vstack([hh, img])
A = head(A, [f"ORIGINAL (world, truth)  {run}  contact t {rc['t']:.1f}s  path frames {k0}-{k1}",
             f"red = body at {ks} (solid = contact); dashed = 10.35 cm front-corner circle at {ks[0]}",
             f"at contact: {rc['mode'][:26]}  vx {rc['vx']} vyaw {rc['vyaw']:+.2f}  goal kind {(rc.get('nav') or {}).get('kind')}"])
# right: own map, odom frame; truth -> odom with the contact frame's pair
tx, ty, tth = rc["truth"]; ox, oy, oth = rc["odom"]; a = oth - tth; c, s = math.cos(a), math.sin(a)
to_o = lambda p: (ox + c * (p[0] - tx) - s * (p[1] - ty), oy + s * (p[0] - tx) + c * (p[1] - ty))
SHo = [(nm, np.array([to_o(p) for p in P])) for nm, P in SH if np.hypot(*(P - np.array([tx, ty])).T).min() < 1.5 or (P.min(0) - .5 <= [tx, ty]).all() and (P.max(0) + .5 >= [tx, ty]).all()]
m = np.frombuffer(open(f"{G}{run}.jsonl.map{mg}", "rb").read(), np.uint8).reshape(200, 200)
oi, oj = map(int, open(f"{G}{run}.jsonl.map{mg}.org").read().split())
rep = None
if REP:
    rep = set()
    for f in (f"{REP}_rep_pose.txt", f"{REP}_rep_corner.txt"):
        for l in open("/Users/samsung-pc/MicroduckLab/nav_work/nav/g/check19/" + f):
            v = l.split()
            if v[0] == "S" and int(v[1]) == kc: rep.add((round(float(v[2]), 3), round(float(v[3]), 3)))
B = panel(rc["odom"][:2], "odom", SHo, (m, oi, oj), rep)
gt = [json.loads(l)["t"] for l in L if json.loads(l)["goal"] == mg][-1]
B = head(B, [f"ROBOT'S MAP: local map{mg} snapshot (t {gt:.1f}s), odometry frame",
             "grey unknown, white floor, pale green clear, blue OBSTACLE; black = true outline",
             "green dashed = turn_r 0.13 zone" + ("; dark X = replayed live-map obstacle cells at contact" if REP else "")])
cv2.imwrite(out, np.hstack([A, np.full((A.shape[0], 6, 3), 80, np.uint8), B])); print(out)
