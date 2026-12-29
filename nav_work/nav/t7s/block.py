"""t7s/block.py JSONL...: blocking success of FOLLOW_STRAT=1 runs (truth, scoring only). A block move = a decision in
state "block" with a stand point (vp_w) and an escape centre (esc_w); consecutive ones with the stand point within 0.3 m
are one move. Arrival = robot (truth) within 0.4 m of the stand point within 20 s. At arrival the mover is 'heading to
the exit' when its 1 s velocity points within 70 deg of the escape centre (speed > 0.1 m/s). Route changed = it does
not come within 0.6 m of the escape centre in the next 10 s. Also: seconds per state, and in-view share per state."""
import sys, json, math, collections
tot = collections.Counter()
for f in sys.argv[1:]:
    R = []
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        fo = r.get("follow")
        if fo: R.append((r["sim_t"], r["truth"], fo))
    ev = []; st_t = collections.Counter(); st_iv = collections.Counter(); cur = None; prev_t = None
    for t, tr, fo in R:
        d = fo.get("dec") or {}
        ch = d.get("choose") if isinstance(d, dict) else None
        if isinstance(ch, dict) and "st" in ch:
            cur = ch["st"]
            b = ch.get("blk") or {}
            if cur == "block" and ch.get("vp_w") and isinstance(b, dict) and b.get("esc_w"):
                if not ev or math.dist(ev[-1][1], ch["vp_w"]) > 0.3: ev.append((t, ch["vp_w"], b["esc_w"]))
        elif d: cur = None
        if prev_t is not None and fo.get("kind") == "follow" and cur:
            st_t[cur] += t - prev_t; st_iv[cur] += (t - prev_t) * bool(fo.get("in_view"))
        prev_t = t
    T = [x[0] for x in R]
    import bisect
    def at(t):
        k = min(bisect.bisect_left(T, t), len(R) - 1); return R[k]
    c = collections.Counter()
    for t0, vp, esc in ev:
        c["moves"] += 1
        arr = next((x for x in R if t0 <= x[0] <= t0 + 20 and math.dist(x[1][:2], vp) < 0.4), None)
        if not arr: continue
        c["arrived"] += 1; ta = arr[0]
        m1 = arr[2].get("mover_w"); m0 = at(ta - 1.0)[2].get("mover_w")
        if not m1 or not m0: continue
        v = (m1[0] - m0[0], m1[1] - m0[1]); sp = math.hypot(*v); e = (esc[0] - m1[0], esc[1] - m1[1])
        if sp < 0.1 or math.hypot(*e) < 0.6: continue
        if (v[0] * e[0] + v[1] * e[1]) / (sp * math.hypot(*e)) < math.cos(math.radians(70)): continue
        c["heading"] += 1
        reached = any(x[2].get("mover_w") and math.dist(x[2]["mover_w"], esc) < 0.6 for x in R if ta <= x[0] <= ta + 10)
        c["changed" if not reached else "escaped"] += 1
    tot.update(c)
    sts = " ".join(f"{k} {st_t[k]:.0f}s iv {100*st_iv[k]/max(st_t[k],1e-9):.0f}%" for k in sorted(st_t))
    print(f"{f.split('/')[-1]}: {dict(c)} | {sts}")
print("TOTAL", dict(tot), f"changed/heading {tot['changed']}/{tot['heading']}")
