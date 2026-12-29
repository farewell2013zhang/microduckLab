import json, sys, glob, numpy as np
# obs_votes.py RUN.jsonl...: ToF obstacle (zh) / floor (zf) points of MCL-logged runs put into the world with the TRUE pose,
# counted per 5 cm cell (same grid phase as nothing in particular: x0=y0=-5). Prints the cells around the coffee table
# and the two stools with hits / floor and what the SLAM rule (hits >= 2 and 2*hits >= floor) says.
R5 = 0.05; X0 = -5.0
H = np.zeros((200, 200), int); F = np.zeros((200, 200), int); nfr = 0
for f in sys.argv[1:]:
    for l in open(f):
        if not l.startswith('{"d_odom'): continue
        r = json.loads(l); m = r.get("mcl")
        if not m or not m.get("zh") and not m.get("zf"): continue
        nfr += 1
        x, y, a = r["truth"]; c, s = np.cos(a), np.sin(a)
        for key, A in (("zh", H), ("zf", F)):
            P = np.array(m.get(key) or [], float).reshape(-1, 2)
            if len(P) == 0: continue
            wx = x + c * P[:, 0] - s * P[:, 1]; wy = y + s * P[:, 0] + c * P[:, 1]
            i = ((wx - X0) / R5).astype(int); j = ((wy - X0) / R5).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < 200) & (j < 200)
            np.add.at(A, (j[ok], i[ok]), 1)
print("frames", nfr)
def show(name, xa, xb, ya, yb):
    print(f"== {name}: rows y high->low, each cell hits/floor, * = obstacle by the rule")
    i0, i1 = int((xa - X0) / R5), int((xb - X0) / R5); j0, j1 = int((ya - X0) / R5), int((yb - X0) / R5)
    print("       " + " ".join(f"{X0 + (i + .5) * R5:7.2f}" for i in range(i0, i1 + 1)))
    for j in range(j1, j0 - 1, -1):
        row = []
        for i in range(i0, i1 + 1):
            h, fl = H[j, i], F[j, i]; ob = h >= 2 and 2 * h >= fl
            row.append(f"{h:3d}/{fl:<3d}{'*' if ob else ' '}")
        print(f"{X0 + (j + .5) * R5:6.2f} " + " ".join(row))
show("coffee table liv_table top x -3.1..-2.5 y -1.2..-0.8 (legs at x -3.07/-2.53, y -1.18/-0.82)", -3.25, -2.35, -1.35, -0.65)
show("kit_stool1 centre (-2.70, 0.95) r 0.10", -2.90, -2.50, 0.75, 1.15)
show("kit_stool2 centre (-1.70, 0.95) r 0.10", -1.90, -1.50, 0.75, 1.15)
