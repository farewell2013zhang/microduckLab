"""t5b/oracle.py V RUN.jsonl [...]: upper bound on "in view" for a robot that walks at V m/s and knows the mover's
whole future path (truth). Dynamic programming backward in time on a 5 cm grid of truth free floor (>= 0.15 m
clearance): V_t(c) = dt x [mover visible from c at t and the frame is in a follow goal] + max over c and its 4
neighbours of V_{t+dt}; dt = 0.05 / V. Visible = no truth view blocker in between (polar ray cast from the mover, 720
bins), 0.45-20 m; the head / body can always face it (an upper bound). Start: the robot's truth cell at the first
acquisition. Reports oracle in-view share of follow-goal time vs the run's own, and the blocked share the oracle
leaves (= unavoidable at this speed even with perfect foresight)."""
import sys, json, math
import numpy as np, cv2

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


def vis_map(q):
    ii = ((q[0] + RX - hd["x0"]) / hd["res"]).astype(np.int32); jj = ((q[1] + RY - hd["y0"]) / hd["res"]).astype(np.int32)
    inb = (ii >= 0) & (jj >= 0) & (ii < hd["w"]) & (jj < hd["h"])
    hit = np.zeros(ii.shape, bool); hit[inb] = VB[jj[inb], ii[inb]]
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), len(STEPS) - 1)
    rng = STEPS[first]
    dx, dy = PX - q[0], PY - q[1]; d = np.hypot(dx, dy)
    bi = ((np.arctan2(dy, dx) % (2 * math.pi)) / (2 * math.pi) * NB).astype(int) % NB
    ok = (d >= 0.45) & (d <= np.minimum(rng[bi], 20.0))
    m = np.zeros((H5, W5), np.float32); m[JS[ok], IS[ok]] = 1.0
    return m


def run(v, path):
    R = [json.loads(l) for l in open(path)]
    R = [r for r in R if r.get("follow")]
    acq = [k for k, r in enumerate(R) if r["follow"].get("on")]
    W = [r for r in R[acq[0]:] if r["follow"].get("kind") not in ("home",)]
    t = np.array([r["sim_t"] for r in W]); dtf = np.diff(t, append=t[-1])
    fol = np.array([r["follow"].get("kind") == "follow" for r in W])
    iv = np.array([bool(r["follow"]["in_view"]) for r in W])
    mvk = [k for k, r in enumerate(W) if r["follow"].get("mover_w")]
    tm = t[mvk]; pm = np.array([W[k]["follow"]["mover_w"] for k in mvk])
    dt = G / v
    ts = np.arange(t[0], t[-1], dt)
    folI = np.interp(ts, t, fol.astype(float)) > 0.5
    NEG = np.float32(-1e9)
    V = np.zeros((H5, W5), np.float32); V[~FREE] = NEG
    S = np.zeros((H5, W5), np.float32)
    for k in range(len(ts) - 1, -1, -1):
        Vn = cv2.dilate(V, KERN)
        Vn[~FREE] = NEG
        if folI[k]:
            q = (float(np.interp(ts[k], tm, pm[:, 0])), float(np.interp(ts[k], tm, pm[:, 1])))
            vm = vis_map(q)
            Vn = Vn + dt * vm
            S += dt * vm
            Vn[~FREE] = NEG
        V = Vn
    p0 = W[0]["truth"]; i0, j0 = int((p0[0] - tx0) / G), int((p0[1] - ty0) / G)
    best = float(V[max(j0 - 3, 0):j0 + 4, max(i0 - 3, 0):i0 + 4].max())
    Tf = (dtf * fol).sum()
    js, is_ = np.unravel_index(int(S.argmax()), S.shape)
    return dict(tag=path.split("/")[-1], v=v, T_fol=Tf, oracle_iv=best / max(folI.sum() * dt, 1e-9), own_iv=(dtf * (fol & iv)).sum() / Tf,
                static=float(S.max()) / max(folI.sum() * dt, 1e-9), static_at=(round(tx0 + (is_ + 0.5) * G, 2), round(ty0 + (js + 0.5) * G, 2)))


if __name__ == "__main__":
    v = float(sys.argv[1])
    out = []
    for p in sys.argv[2:]:
        r = run(v, p); out.append(r)
        print(f"{r['tag']} v {v}: follow {r['T_fol']:.0f} s, oracle in view {r['oracle_iv']:.1%}, best fixed spot {r['static']:.1%} at {r['static_at']}, own {r['own_iv']:.1%}", flush=True)
    print(f"MEAN v {v}: oracle {np.mean([r['oracle_iv'] for r in out]):.1%} fixed {np.mean([r['static'] for r in out]):.1%} own {np.mean([r['own_iv'] for r in out]):.1%}")
