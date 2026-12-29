"""check/fovcheck.py V RUN.jsonl [...]: review of t5b/oracle.py. Re-does the oracle and the best fixed spot with the camera
limit (13.1 deg half view) instead of any line of sight.
 A  LOS only (= oracle.py 'best fixed spot', reproduces it)
 B  fixed spot, body fixed at its best of 16 headings, head +-1.40 rad, the camera aims at the TRUE bearing (oracle aim)
    with slew <= 2.3 rad/s
 C  fixed spot, body may turn (no range limit), oracle aim, camera slew <= 2.3 rad/s
 D  fixed spot, no range limit, slew 2.3 rad/s, realistic knowledge: tracks the true bearing only while locked (lock after
    0.3 s in view, lost after 0.8 s out of view as follow.rs Trk); unlocked: D1 holds the last-seen bearing, D2 holds it
    2 s then sweeps all round at 1.0 rad/s; best of D1 / D2 reported per spot
 O  oracle DP (moves at V, knows the future) with a heading state: 16 body headings, body turn <= 1 rad/s, view window
    = heading +- (1.40 + 13.1 deg), the head aims instantly inside the window (an upper bound with the head range only)
Fixed spots: the 12 best LOS spots (>= 0.3 m apart) are each simulated; reported = the best (hindsight) per model.
Times: in-view share of follow-goal time as oracle.py; vis 0.45-20 m, truth view blockers."""
import sys, json, math
import numpy as np, cv2
sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t5b")
T = np.load("/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz")
occ, tres, tx0, ty0 = T["occ"].astype(bool), float(T["res"]), float(T["x0"]), float(T["y0"])
G = 0.05; f = int(round(G / tres))
occ5 = occ[: occ.shape[0] // f * f, : occ.shape[1] // f * f].reshape(occ.shape[0] // f, f, occ.shape[1] // f, f).any(axis=(1, 3))
FREE = cv2.distanceTransform((~occ5).astype(np.uint8), cv2.DIST_L2, 5) * G >= 0.15
H5, W5 = FREE.shape
b = open("/Users/samsung-pc/MicroduckLab/nav_work/nav/t2/view_blockers.bin", "rb").read(); nl = b.index(b"\n")
hd = json.loads(b[:nl]); VB = np.frombuffer(b[nl + 1:], np.uint8).reshape(hd["h"], hd["w"]).astype(bool)
JS, IS = np.nonzero(FREE)
PX, PY = tx0 + (IS + 0.5) * G, ty0 + (JS + 0.5) * G
NB = 720
ANG = (np.arange(NB) + 0.5) * 2 * math.pi / NB
STEPS = np.arange(0.01, 20.0, 0.01)
RX = np.cos(ANG)[:, None] * STEPS[None, :]; RY = np.sin(ANG)[:, None] * STEPS[None, :]
KERN = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
HALF = math.radians(13.1); HLIM = 1.40; SLEW = 2.3
NH = 16; HA = np.arange(NH) * 2 * math.pi / NH


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


def vis_map(q):
    ii = ((q[0] + RX - hd["x0"]) / hd["res"]).astype(np.int32); jj = ((q[1] + RY - hd["y0"]) / hd["res"]).astype(np.int32)
    inb = (ii >= 0) & (jj >= 0) & (ii < hd["w"]) & (jj < hd["h"])
    hit = np.zeros(ii.shape, bool); hit[inb] = VB[jj[inb], ii[inb]]
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), len(STEPS) - 1)
    rng = STEPS[first]
    dx, dy = PX - q[0], PY - q[1]; d = np.hypot(dx, dy)
    bi = ((np.arctan2(dy, dx) % (2 * math.pi)) / (2 * math.pi) * NB).astype(int) % NB
    ok = (d >= 0.45) & (d <= np.minimum(rng[bi], 20.0))
    return ok, np.arctan2(-dy, -dx)  # visible, bearing cell -> target


def sim_fixed(los, brg, fol, dt, mode, body=None):
    """camera simulation at one spot; los/brg per step; returns in-view time in follow goals"""
    n = len(los); cam = brg[0]; locked = True; vis_t = 0.0; miss_t = 0.0; last_b = brg[0]; unseen = 0.0; sw_dir = 1.0
    tot = 0.0
    lo, hi = (body - HLIM, body + HLIM) if body is not None else (None, None)
    for k in range(n):
        if mode == "oracle" or locked:
            want = brg[k]
        else:
            if mode == "D1" or unseen < 2.0:
                want = last_b
            else:
                want = cam + sw_dir * 1.0 * dt
        if body is not None:  # clip to the head range round the fixed body heading
            want = body + float(np.clip(wrap(want - body), -HLIM, HLIM))
            if mode == "D2" and not locked and unseen >= 2.0 and abs(wrap(want - body)) >= HLIM - 1e-6: sw_dir = -sw_dir
        dlt = float(wrap(want - cam)); cam = wrap(cam + float(np.clip(dlt, -SLEW * dt, SLEW * dt)))
        iv = los[k] and abs(wrap(brg[k] - cam)) <= HALF
        if fol[k] and iv: tot += dt
        if locked:
            miss_t = 0.0 if iv else miss_t + dt
            if iv: last_b = brg[k]; unseen = 0.0
            if miss_t >= 0.8: locked = False; vis_t = 0.0
        else:
            unseen += dt
            vis_t = vis_t + dt if iv else 0.0
            if vis_t >= 0.3: locked = True; miss_t = 0.0; last_b = brg[k]; unseen = 0.0
    return tot


def run(v, path, dts=0.1):
    R = []
    for l in open(path):
        try: r = json.loads(l)
        except Exception: continue
        if r.get("follow"): R.append(r)
    acq = [k for k, r in enumerate(R) if r["follow"].get("on")]
    W = [r for r in R[acq[0]:] if r["follow"].get("kind") not in ("home",)]
    t = np.array([r["sim_t"] for r in W])
    fol = np.array([r["follow"].get("kind") == "follow" for r in W])
    mvk = [k for k, r in enumerate(W) if r["follow"].get("mover_w")]
    tm = t[mvk]; pm = np.array([W[k]["follow"]["mover_w"] for k in mvk])
    ts = np.arange(t[0], t[-1], dts)
    folI = np.interp(ts, t, fol.astype(float)) > 0.5
    Q = np.c_[np.interp(ts, tm, pm[:, 0]), np.interp(ts, tm, pm[:, 1])]
    Tf = folI.sum() * dts
    # LOS maps at every step (store visibility per free cell and bearing for top spots later)
    S = np.zeros(len(JS)); VIS = np.zeros((len(ts), len(JS)), bool)
    for k in range(len(ts)):
        ok, _ = vis_map(Q[k]); VIS[k] = ok
        if folI[k]: S += dts * ok
    # oracle with heading state (dt = G / v)
    dto = G / v; to = np.arange(t[0], t[-1], dto); folO = np.interp(to, t, fol.astype(float)) > 0.5
    QO = np.c_[np.interp(to, tm, pm[:, 0]), np.interp(to, tm, pm[:, 1])]
    turn = max(1, int(round(1.0 * dto / (2 * math.pi / NH))))  # bins per step
    NEG = np.float32(-1e9)
    V = np.zeros((NH, H5, W5), np.float32); V[:, ~FREE] = NEG
    Vlos = np.zeros((H5, W5), np.float32); Vlos[~FREE] = NEG
    for k in range(len(to) - 1, -1, -1):
        Vd = np.stack([cv2.dilate(V[h], KERN) for h in range(NH)])
        Vn = Vd.copy()
        for s in range(1, turn + 1):
            Vn = np.maximum(Vn, np.roll(Vd, s, axis=0)); Vn = np.maximum(Vn, np.roll(Vd, -s, axis=0))
        Vl = cv2.dilate(Vlos, KERN)
        if folO[k]:
            ok, br = vis_map(QO[k])
            m = np.zeros((H5, W5), np.float32); m[JS[ok], IS[ok]] = 1.0; Vl = Vl + dto * m
            for h in range(NH):
                inwin = np.abs(wrap(br - HA[h])) <= HLIM + HALF
                mh = np.zeros((H5, W5), np.float32); mh[JS[ok & inwin], IS[ok & inwin]] = 1.0
                Vn[h] += dto * mh
        Vn[:, ~FREE] = NEG; Vl[~FREE] = NEG
        V = Vn; Vlos = Vl
    p0 = W[0]["truth"]; i0, j0 = int((p0[0] - tx0) / G), int((p0[1] - ty0) / G)
    sl = (slice(max(j0 - 3, 0), j0 + 4), slice(max(i0 - 3, 0), i0 + 4))
    Tfo = folO.sum() * dto
    o_los = float(Vlos[sl].max()) / Tfo; o_fov = float(V[:, sl[0], sl[1]].max()) / Tfo
    # fixed spots
    order = np.argsort(-S); spots = []
    for c in order:
        p = (PX[c], PY[c])
        if all(math.hypot(p[0] - PX[s], p[1] - PY[s]) >= 0.3 for s in spots):
            spots.append(c)
        if len(spots) >= 12: break
    res = []
    for c in spots:
        los = VIS[:, c]; brg = np.arctan2(Q[:, 1] - PY[c], Q[:, 0] - PX[c])
        A = S[c] / Tf
        B = max(sim_fixed(los, brg, folI, dts, "oracle", body=h) for h in HA) / Tf
        C = sim_fixed(los, brg, folI, dts, "oracle") / Tf
        D = max(sim_fixed(los, brg, folI, dts, m) for m in ("D1", "D2")) / Tf
        Db = max(sim_fixed(los, brg, folI, dts, m, body=h) for m in ("D1", "D2") for h in HA) / Tf
        res.append(dict(p=(round(PX[c], 2), round(PY[c], 2)), A=A, B=B, C=C, D=D, Db=Db))
    best = {k: max(r[k] for r in res) for k in ("A", "B", "C", "D", "Db")}
    return dict(tag=path.split("/")[-1], Tf=Tf, o_los=o_los, o_fov=o_fov, best=best, spots=res)


if __name__ == "__main__":
    v = float(sys.argv[1]); out = []
    for p in sys.argv[2:]:
        r = run(v, p); out.append(r); bb = r["best"]
        print(f"{r['tag']}: follow {r['Tf']:.0f} s | oracle LOS {r['o_los']:.1%} FOV {r['o_fov']:.1%} | fixed A(LOS) {bb['A']:.1%} B(fixed body, aim oracle) {bb['B']:.1%} "
              f"C(turn, aim oracle) {bb['C']:.1%} D(turn, acquire) {bb['D']:.1%} Db(fixed body, acquire) {bb['Db']:.1%} | best-A spot {r['spots'][0]['p']} -> B {r['spots'][0]['B']:.1%} D {r['spots'][0]['D']:.1%}", flush=True)
    for k in ("o_los", "o_fov"):
        print(k, f"{np.mean([r[k] for r in out]):.1%}")
    for k in ("A", "B", "C", "D", "Db"):
        print("fixed", k, f"{np.mean([r['best'][k] for r in out]):.1%}")
    json.dump(out, open("/Users/samsung-pc/MicroduckLab/nav_work/nav/t5b/check/fovcheck_b.json", "w"), default=float)
