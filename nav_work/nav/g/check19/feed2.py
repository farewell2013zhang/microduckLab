"""feed2.py RUN K1 CX CY MODE: replay stdin (as check15/feed.py) for frames 0..K1, ONE query per frame: MODE corner =
the true point (CX, CY) mapped into odometry with that frame's truth/odom pair; MODE pose = the odometry pose itself.
check15_replay then prints every obstacle cell centre within 0.20 m of that query ("S k x y") and its cell."""
import json, math, sys
run, k1, cx, cy, mode = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
for k, l in enumerate(open(G + run + ".jsonl")):
    if k > k1: break
    if not l.startswith('{"d_odom'): continue
    d = json.loads(l)
    if not d.get("tofz"): continue
    o, tr, h = d["odom"], d["truth"], d["head"]; sp = h["tof_pos"]
    print("F", k, d["t"], *o, sp[0], sp[1], sp[2] + h["trunk_h"])
    for x, y in d["tofz"]["zh"]: print("H", x, y)
    for x, y in d["tofz"]["zf"]: print("L", x, y)
    for x, y in d["tofz"].get("zd", []): print("D", x, y)
    if mode == "pose":
        print("Q", o[0], o[1])
    else:
        c, s = math.cos(tr[2]), math.sin(tr[2]); co, so = math.cos(o[2]), math.sin(o[2])
        dx, dy = cx - tr[0], cy - tr[1]; rx, ry = c * dx + s * dy, -s * dx + c * dy
        print("Q", o[0] + co * rx - so * ry, o[1] + so * rx + co * ry)
