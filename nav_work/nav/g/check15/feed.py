"""feed.py RUN K0 K1 CX CY [R]: write replay stdin for frames (all-line index) K0..K1 of g/RUN.jsonl, with query
points on a 5 cm grid within R (default 0.12) m of the TRUTH point (CX, CY), mapped into odometry per frame."""
import json, math, sys
run, k0, k1, cx, cy = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
R = float(sys.argv[6]) if len(sys.argv) > 6 else 0.12
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
qs = [(cx + i * .05, cy + j * .05) for i in range(-3, 4) for j in range(-3, 4) if math.hypot(i * .05, j * .05) <= R + 1e-9]
for k, l in enumerate(open(G + run + ".jsonl")):
    if k < k0: continue
    if k > k1: break
    if not l.startswith('{"d_odom'): continue
    d = json.loads(l)
    if "tofz" not in d or d["tofz"] is None: continue
    o, tr, h = d["odom"], d["truth"], d["head"]
    sp = h["tof_pos"]
    print("F", k, d["t"], *o, sp[0], sp[1], sp[2] + h["trunk_h"])
    for x, y in d["tofz"]["zh"]: print("H", x, y)
    for x, y in d["tofz"]["zf"]: print("L", x, y)
    for x, y in d["tofz"].get("zd", []): print("D", x, y)
    # truth -> robot -> odom
    c, s = math.cos(tr[2]), math.sin(tr[2])
    co, so = math.cos(o[2]), math.sin(o[2])
    for qx, qy in qs:
        dx, dy = qx - tr[0], qy - tr[1]
        rx, ry = c * dx + s * dy, -s * dx + c * dy
        print("Q", o[0] + co * rx - so * ry, o[1] + so * rx + co * ry, f"# {qx:.3f} {qy:.3f}")
