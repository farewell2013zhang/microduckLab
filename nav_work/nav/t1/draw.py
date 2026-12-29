"""t1/draw.py SEED OUT.png [T_FROM T_TO] - one stretch: truth map (grey), robot path (blue), true target (green),
estimated main mode (red, while seen: solid dots; unseen: hollow), drawn in the world frame
(estimate odom -> world through each frame's truth/odom pair). Default stretch: around the longest seen-then-lost run."""
import sys, json, math, numpy as np, cv2
s = int(sys.argv[1]); out = sys.argv[2]
G = [json.loads(l) for l in open(f"t1/x3_s{s}_t{s}.jsonl")]; E = [json.loads(l) for l in open(f"t1/x3_s{s}_t{s}.est.jsonl")]
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ = T["occ"]; x0, y0, r = float(T["x0"]), float(T["y0"]), float(T["res"])
if len(sys.argv) > 4:
    ta, tb = float(sys.argv[3]), float(sys.argv[4])
else:  # the seen stretch with the most observations followed by 30 s
    best = (0, 0, 0); a = None; n = 0
    for g in G:
        if g["obs"]:
            a = a or g["t"]; n += 1
        elif a and g["drop"]:
            if n > best[0]: best = (n, a, g["t"])
            a = None; n = 0
    ta, tb = best[1] - 5, best[2] + 30
S = 1 / r / 1.0
img = np.full((occ.shape[0], occ.shape[1], 3), 255, np.uint8); img[occ] = (150, 150, 150)
def P(x, y): return (int((x - x0) / r), int((y - y0) / r))
def w(rob, od, q):
    dx, dy = q[0] - od[0], q[1] - od[1]; c, sn = math.cos(od[2]), math.sin(od[2]); lx, ly = c * dx + sn * dy, -sn * dx + c * dy
    c2, s2 = math.cos(rob[2]), math.sin(rob[2]); return (rob[0] + c2 * lx - s2 * ly, rob[1] + s2 * lx + c2 * ly)
for g, e in zip(G, E):
    if not (ta <= g["t"] <= tb): continue
    cv2.circle(img, P(*g["rob_w"][:2]), 2, (255, 120, 0), -1)
    cv2.circle(img, P(*g["tgt_w"]), 2, (0, 160, 0), -1)
    if e["active"]:
        m = w(g["rob_w"], g["odom"], e["mode"])
        cv2.circle(img, P(*m), 4, (0, 0, 230), -1 if g["obs"] else 1)
img = cv2.flip(img, 0)
cv2.putText(img, f"s{s} t {ta:.0f}-{tb:.0f}s  blue robot, green true target, red estimate (filled seen, hollow unseen)", (10, 25), 0, 0.6, (0, 0, 0), 1)
cv2.imwrite(out, img); print(out, ta, tb)
