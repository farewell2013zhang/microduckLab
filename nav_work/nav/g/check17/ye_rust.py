"""Exact replay of the Rust YAW_SCALE_EST rule (main.rs 1603-1660): no clear, ye_big start, deadband, clamp.
Also: truth-based check of the camera axis angle (phi + true yaw mod 90 should be constant)."""
import json, math, sys, bisect, random
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
Q = math.pi / 2
def wrap(a, p): return (a + p / 2) % p - p / 2
def load(run):
    T, RAW, TRU = [], [], []
    raw, prev, k, tr, ptr = 0.0, None, 0.0, 0.0, None
    for l in open(G + run + ".jsonl"):
        if not l.startswith('{"d_odom'): continue
        r = json.loads(l); th = r["odom"][2]; tt = r["truth"][2]
        if prev is not None:
            raw += wrap(th - prev, 2 * math.pi) * (1 + k)
            tr += wrap(tt - ptr, 2 * math.pi)
        prev = th; ptr = tt; k = r.get("yaw_k", 0.0) or 0.0
        T.append(r.get("sim_t0", r["sim_t"])); RAW.append(raw); TRU.append(tr)
    cam = [tuple(map(float, l.split())) for l in open(G + run + ".cam.txt") if len(l.split()) == 4]
    return T, RAW, TRU, cam
def interp(T, X, t):
    i = bisect.bisect_left(T, t)
    if i == 0 or i >= len(T): return None
    return X[i - 1] + (X[i] - X[i - 1]) * min(1, max(0, (t - T[i - 1]) / max(T[i] - T[i - 1], 1e-6)))
MAXD = 1e9
def est(T, RAW, cam, mind=150, clear=False, big=300, dead=0.015, trace=None, TRU=None):
    k = 0.0; hist = []; pairs = []; cov = 0.0; bigv = 0.0; ks = []; info = []
    for row in cam:
        t, s4, c4, w = row[:4]
        if w < 2 or math.hypot(s4, c4) / w < 0.3: continue
        raw = interp(T, RAW, t)
        if raw is None: continue
        phi = math.atan2(s4, c4) / 4
        hist = [h for h in hist if t - h[0] <= 15]
        h0 = next((h for h in hist if math.radians(mind) <= abs(raw - h[2]) <= math.radians(MAXD)), None)
        if h0:
            draw = raw - h0[2]; base = draw / (1 + k); m = -(phi - h0[1])
            off = wrap(m - base, Q)
            if abs(off) < 0.1 * abs(base) + math.radians(3):
                dt = base + off; pk = (draw - dt) / dt
                pairs.append((pk, dt * dt)); cov += abs(dt); bigv = max(bigv, abs(dt))
                if TRU is not None:
                    tt = interp(T, TRU, t) - interp(T, TRU, h0[0])
                    info.append((t, h0[0], math.degrees(draw), math.degrees(dt), math.degrees(tt), pk))
                if (cov >= 4 * 2 * math.pi and len(pairs) >= 6) or bigv >= math.radians(big):
                    v = sorted(pairs); half = sum(q[1] for q in v) / 2; acc = 0
                    for q in v:
                        acc += q[1]
                        if acc >= half:
                            k = 0.0 if abs(q[0]) < dead else max(-0.1, min(0.1, q[0])); break
            if clear: hist = []
        hist.append((t, phi, raw))
        ks.append((t, k))
    return ks, pairs, info
def at(ks, c):
    v = 0.0
    for t, k in ks:
        if t <= c: v = k
    return v
