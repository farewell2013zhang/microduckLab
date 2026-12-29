import json, sys, numpy as np
# mov.py RUN [GOAL...]: which loose objects moved (> 5 cm from start), when, during which goal, where to;
# for the given goals: per object, closest distance to the robot (truth) and object position then.
run = sys.argv[1]; goals = [int(g) for g in sys.argv[2:]]
M = [json.loads(l) for l in open(run + ".mov.jsonl")]
names = sorted(M[0]["movables"])
start = {n: np.array(M[0]["movables"][n]) for n in names}
for n in names:
    P = np.array([m["movables"][n] for m in M]); d = np.hypot(*(P - start[n]).T)
    if d.max() < 0.05:
        continue
    moves = []
    prev = start[n]
    for m, p in zip(M, P):
        if np.hypot(*(p - prev)) > 0.05:
            moves.append(f"t{m['sim_t']:.0f}/g{m['goal']}->({p[0]:.2f},{p[1]:.2f})")
            prev = p
    print(f"{n}: start ({start[n][0]:.2f},{start[n][1]:.2f}) end ({P[-1][0]:.2f},{P[-1][1]:.2f}) moved {d[-1]:.2f} m; steps {' '.join(moves[:12])}{' ...' if len(moves) > 12 else ''}")
for g in goals:
    G = [m for m in M if m["goal"] == g]
    print(f"goal {g}: {len(G)} s")
    for n in names:
        dd = [(np.hypot(m["movables"][n][0] - m["truth"][0], m["movables"][n][1] - m["truth"][1]), m) for m in G]
        dmin, m = min(dd, key=lambda x: x[0])
        if dmin < 0.6:
            p = m["movables"][n]
            print(f"   {n}: closest {dmin:.2f} m at t{m['sim_t']:.0f}, object at ({p[0]:.2f},{p[1]:.2f}), robot ({m['truth'][0]:.2f},{m['truth'][1]:.2f}); within 0.35 m for {sum(x[0] < 0.35 for x in dd)} s")
