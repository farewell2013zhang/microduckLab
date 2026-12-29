# t8 copy of t7o/score_retreat_o.py (t8/runs, TRUTH=v score files)
# t7o/score_retreat_o.py: copy of t6r/score_retreat.py that also reads rows starting with "cs" (LOG_CAMSYNC=1).
"""t6r/score_retreat.py RUN.jsonl [...] [--draw]: design 055 T6r retreat scoring per run (truth).
retreats (unique t0), retreat time, % of retreat time the target is in view (fake tracker in_view = truth), glances
during retreat (dropsafe glance starts + FOLLOW_GLANCE starts), retreat-memory picks (rm log, T6r only), min truth
distance trunk -> stairwell (all goals / during retreat), approaches < 0.15 m, falls (log FALLEN), penalised
collisions, in view % (whole window) and coverage % from the run log. --draw: every fall / penalised collision /
near-drop (< 0.15 m) event drawn to RUN_ev_<kind>_t<T>.png (truth map, drops red, path t-15..t+3 s blue, robot red
disk + heading, mover green), paths printed."""
import sys, json, os, re, math
import numpy as np, cv2
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
drop = T["drop"].copy(); r = float(T["res"]); x0 = float(T["x0"]); y0 = float(T["y0"])
i0, i1 = int((-3.9 - x0) / r), int((3.9 - x0) / r); j0, j1 = int((-2.9 - y0) / r), int((2.9 - y0) / r)
m = np.zeros_like(drop); m[j0:j1, i0:i1] = drop[j0:j1, i0:i1]
DIST = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * r
def dd(x, y):
    jj, ii = int((y - y0) / r), int((x - x0) / r)
    if not (0 <= jj < DIST.shape[0] and 0 <= ii < DIST.shape[1]): return 9.0
    return float(DIST[jj, ii])
def px(p): return (int((p[0] - x0) / r), int((p[1] - y0) / r))

def draw(jl, R, t_ev, kind, info):
    occ = None
    for k in ("occ", "obst", "wall", "free"):
        if k in T.files: occ = (k, T[k]); break
    h, w = drop.shape
    im = np.full((h, w, 3), 255, np.uint8)
    if occ is not None:
        a = occ[1].astype(bool)
        im[a if occ[0] != "free" else ~a] = (150, 150, 150)
    im[m.astype(bool)] = (60, 60, 230)
    win = [d for d in R if t_ev - 15 <= d["sim_t"] <= t_ev + 3 and d.get("truth")]
    if len(win) > 1:
        cv2.polylines(im, [np.array([px(d["truth"]) for d in win], np.int32)], False, (255, 0, 0), 1)
    d = min(R, key=lambda d: abs(d["sim_t"] - t_ev)); p = d["truth"]
    cv2.circle(im, px(p), max(1, int(0.103 / r)), (0, 0, 255), 1)
    cv2.line(im, px(p), px([p[0] + 0.25 * math.cos(p[2]), p[1] + 0.25 * math.sin(p[2])]), (0, 0, 255), 1)
    mw = (d.get("follow") or {}).get("mover_w")
    if mw: cv2.circle(im, px(mw), 3, (0, 160, 0), -1)
    c = px(p); im = cv2.flip(im, 0); cy = h - 1 - c[1]
    im = im[max(0, cy - 60):cy + 60, max(0, c[0] - 60):c[0] + 60]
    im = cv2.resize(im, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
    fo = d.get("follow") or {}
    txt = [f"{os.path.basename(jl)[:-6]} {kind} t={d['sim_t']:.1f} drop d={dd(*p[:2]):.2f} m", f"act={fo.get('act')} kind={(d.get('nav') or {}).get('kind')} ds={(d.get('ds') or {}).get('l')} rm={fo.get('rm')}", info]
    for k, s in enumerate(txt):
        cv2.putText(im, s[:90], (4, 14 + 15 * k), 0, 0.42, (0, 0, 0), 1)
    fn = jl[:-6] + f"_ev_{kind}_t{t_ev:.0f}.png"; cv2.imwrite(fn, im); return fn

def score(jl, do_draw):
    R = []
    for l in open(jl):
        if '"d_odom"' not in l[:20000]: continue  # t7o: LOG_CAMSYNC rows start with "cs"
        try: R.append(json.loads(l))
        except Exception: pass
    R = [d for d in R if d.get("sim_t") is not None and d.get("truth")]
    log = os.path.join(os.path.dirname(jl), "log_" + os.path.basename(jl).replace(".jsonl", ".txt"))
    s = open(log).read() if os.path.exists(log) else ""
    g = lambda p: (lambda mm: mm.group(1) if mm else None)(re.search(p, s))
    fell = int("FALLEN" in s); pen = g(r"penalised collision events ([0-9]+)"); cov = g(r"coverage of reachable floor ([0-9.]+)%")
    iv_all = g(r"in view ([0-9.]+)%  locked")
    t0s = set(); tr = tiv = 0.0; ng = 0; mn = mnr = 9.0; app = []; inside = False; prev = None; prev_ds = None; prev_ng = None
    rm_mem = rm_n = 0; rm_glance_ok = 0
    for d in R:
        fo = d.get("follow") or {}
        t = d["sim_t"]; dt = min(t - prev["sim_t"], 0.5) if prev else 0.0
        dist = dd(*d["truth"][:2]); mn = min(mn, dist)
        ret = fo.get("act") == "Retreat"
        dsl = (d.get("ds") or {}).get("l"); ngl = (fo.get("t5") or {}).get("n_glance")
        if ret:
            if fo.get("retreat"): t0s.add(fo["retreat"]["t0"])
            tr += dt; tiv += dt * bool(fo.get("in_view")); mnr = min(mnr, dist)
            if dsl and dsl.startswith("glance") and not (prev_ds or "").startswith("glance"): ng += 1
            if ngl is not None and prev_ng is not None and ngl > prev_ng: ng += 1
            rm = fo.get("rm")
            if rm:
                rm_n += 1; rm_mem += bool(rm.get("mem")); rm_glance_ok += bool(rm.get("noglance"))
        if dist < 0.15 and not inside: app.append(round(t, 1)); inside = True
        if dist > 0.2: inside = False
        prev = d; prev_ds = dsl; prev_ng = ngl
    res = dict(run=os.path.basename(jl)[:-6], fall=fell, pen=int(pen) if pen else None, cov=float(cov) if cov else None,
               iv=float(iv_all) if iv_all else None, n_ret=len(t0s), t_ret=tr, iv_ret=(tiv / tr if tr > 0 else float("nan")),
               glances=ng, min_all=mn, min_ret=mnr, near=app, rm=(rm_n, rm_mem, rm_glance_ok))
    pngs = []
    if do_draw:
        evs = [("near", t) for t in app]
        if fell:
            # T20 fix: the log line is "FALLEN at goal N, truth [...]" (no time; the old regex read N as t). Use an explicit
            # "FALLEN ... t=X" if a logger ever writes one, else the last logged row's sim_t (the fall ends the run).
            ft = g(r"FALLEN[^\n]*?\bt=([0-9.]+)")
            evs.append(("fall", float(ft) if ft else R[-1]["sim_t"]))
        for l in s.splitlines():
            if "PENALISED" in l:
                mm = re.search(r"t=([0-9.]+)", l)
                if mm: evs.append(("coll", float(mm.group(1))))
        for k, t in evs:
            pngs.append(draw(jl, R, t, k, ""))
    res["pngs"] = pngs
    return res

if __name__ == "__main__":
    dr = "--draw" in sys.argv
    print("| run | falls | pen | retreats | retreat s | in view in retreat % | glances in retreat | min drop all / retreat m | near<0.15 | in view % | coverage % | rm frames/mem/noglance |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for jl in [a for a in sys.argv[1:] if not a.startswith("--")]:
        q = score(jl, dr)
        f = lambda v, fm="%.1f": "-" if v is None else fm % v
        print(f"| {q['run']} | {q['fall']} | {f(q['pen'], '%d')} | {q['n_ret']} | {q['t_ret']:.1f} | {100 * q['iv_ret']:.0f} | {q['glances']} | {q['min_all']:.2f} / {q['min_ret']:.2f} | {q['near']} | {f(q['iv'])} | {f(q['cov'])} | {q['rm']} |")
        for p in q["pngs"]: print("   drawn", p)
