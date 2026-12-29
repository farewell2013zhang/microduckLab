"""movtrack.py RUN OBJ R_OBJ: object position from RUN.mov.jsonl over sim_t, moves > 1 cm, and robot body (box as in
mov_events.py) to object-centre distance minus R_OBJ per log frame when < 0.25 m (body gap), with goal/kind/mode."""
import json, sys, numpy as np
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
run, obj, ro = sys.argv[1], sys.argv[2], float(sys.argv[3])
M = [json.loads(l) for l in open(G + run + ".mov.jsonl")]
ts = np.array([m["sim_t"] for m in M]); P = np.array([m["movables"][obj] for m in M])
mv = np.r_[0, np.hypot(*np.diff(P, axis=0).T)]
print(run, obj, "start", P[0].round(3), "end", P[-1].round(3), "moved total", round(float(np.hypot(*(P[-1] - P[0]))), 3))
for i in np.where(mv > 0.01)[0]:
    print(f"  move at sim_t {ts[i-1]:.1f}-{ts[i]:.1f}: {P[i-1].round(3)} -> {P[i].round(3)} ({mv[i]*100:.1f} cm)")
BX = np.array([[-0.048, -0.071], [0.075, -0.071], [0.075, 0.071], [-0.048, 0.071]])
def gap(tr, q):
    c, s = np.cos(tr[2]), np.sin(tr[2]); d = np.array(q) - tr[:2]; l = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    cl = np.clip(l, BX.min(0), BX.max(0)); return np.hypot(*(l - cl)) - ro
R = [json.loads(l) for l in open(G + run + ".jsonl") if l.startswith('{"d_odom')]
prev_close = False
for r in R:
    i = min(np.searchsorted(ts, r["sim_t"]), len(ts) - 1)
    g = gap(np.array(r["truth"]), P[i])
    close = g < 0.03
    if close and not prev_close:
        nv = r.get("nav") or {}
        print(f"  near: t {r['t']:.1f} sim_t {r['sim_t']:.1f} gap {g*100:.1f} cm goal {r['goal']} kind {nv.get('kind')} mode {str(r['mode'])[:30]} truth {np.round(r['truth'],2).tolist()} obj {P[i].round(2).tolist()}")
    prev_close = close
