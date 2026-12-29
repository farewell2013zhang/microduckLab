"""t5b/gaitsw.py RUN.jsonl ...: walk <-> turn-in-place switches (vx > 0.05 vs vx = 0 and |vyaw| >= 0.5): per minute over the
run, the most in any 5 s window, and in the last 5 s; also with |head| > 1.0 at the switch."""
import sys, json
for run in sys.argv[1:]:
    st = []; 
    for l in open(run):
        try: r = json.loads(l)
        except Exception: continue
        vx = r.get("vx") or 0; vy = r.get("vyaw") or 0; t = r.get("sim_t"); h = ((r.get("follow") or {}).get("head") or {}).get("j", 0.0)
        s = "W" if vx > 0.05 else "T" if abs(vy) >= 0.5 else "S"
        st.append((t, s, h))
    sw = [(b[0], abs(b[2]) > 1.0) for a, b in zip(st[:-1], st[1:]) if {a[1], b[1]} == {"W", "T"}]
    T = st[-1][0] - st[0][0]
    ts = [x[0] for x in sw]
    import bisect
    mx = max((bisect.bisect_right(ts, t + 5) - i for i, t in enumerate(ts)), default=0)
    last = sum(1 for x in ts if x > st[-1][0] - 5)
    print(f"{run.split('/')[-1]:22s} switches {len(sw)} ({60 * len(sw) / T:.1f}/min), with |head|>1 {sum(1 for x in sw if x[1])}, max in 5 s {mx}, last 5 s {last}")
