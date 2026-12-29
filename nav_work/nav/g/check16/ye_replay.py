"""ye_replay.py: offline replay of the twin's YAW_SCALE_EST on logged runs (raw yaw rebuilt from odom heading and logged yaw_k).
Variants: (min turn deg, weight power, start coverage in turns, min pairs). Prints final k and k at 60/150 s."""
import json, math, sys, bisect
G = "/Users/samsung-pc/MicroduckLab/nav_work/nav/g/"
def load(run):
    T, RAW = [], []
    raw, prev, k = 0.0, None, 0.0
    for l in open(G + run + ".jsonl"):
        if not l.startswith('{"d_odom'): continue
        r = json.loads(l); th = r["odom"][2]
        if prev is not None:
            d = (th - prev + math.pi) % (2 * math.pi) - math.pi
            raw += d * (1 + k)
        prev = th; k = r.get("yaw_k", 0.0) or 0.0
        T.append(r["sim_t"]); RAW.append(raw)
    cam = [tuple(map(float, l.split())) for l in open(G + run + ".cam.txt") if len(l.split()) == 4]
    return T, RAW, cam
def run_est(T, RAW, cam, mind, wp, cov0, n0):
    q90 = math.pi / 2; k = 0.0; hist = []; pairs = []; cov = 0.0; out = {}
    for t, s4, c4, w in cam:
        if w < 2 or math.hypot(s4, c4) / w < 0.3: continue
        i = bisect.bisect_left(T, t)
        if i == 0 or i >= len(T): continue
        raw = RAW[i - 1] + (RAW[i] - RAW[i - 1]) * ((t - T[i - 1]) / max(T[i] - T[i - 1], 1e-6))
        phi = math.atan2(s4, c4) / 4
        hist = [h for h in hist if t - h[0] <= 15]
        h0 = next((h for h in hist if abs(raw - h[2]) >= math.radians(mind)), None)
        if h0:
            draw = raw - h0[2]; base = draw / (1 + k); m = -(phi - h0[1])
            off = (m - base + q90 / 2) % q90 - q90 / 2
            if abs(off) < 0.1 * abs(base) + math.radians(3):
                dt = base + off; pairs.append(((draw - dt) / dt, abs(dt) ** wp)); cov += abs(dt)
                if cov >= cov0 * 2 * math.pi and len(pairs) >= n0:
                    v = sorted(pairs); half = sum(q[1] for q in v) / 2; acc = 0
                    for q in v:
                        acc += q[1]
                        if acc >= half: k = max(-0.1, min(0.1, q[0])); break
            hist = []
        hist.append((t, phi, raw))
        for c in (60, 150, 300):
            if t <= c: out[c] = k
    out["end"] = k; out["n"] = len(pairs); return out
truth = {"y1_s8L3": 0.03, "a1_s8L3": 0.03}
runs = sys.argv[1:]
V = [(60, 1, 0.75, 1), (150, 1, 0.75, 1), (150, 2, 2, 4), (150, 2, 4, 6), (240, 2, 4, 4), (300, 2, 4, 4)]
for run in runs:
    T, RAW, cam = load(run)
    print(run, "true", truth.get(run, 0.0))
    for v in V:
        o = run_est(T, RAW, cam, *v)
        print("   min%3d w^%d cov%.2f n%d:" % v, " ".join(f"{c}:{o.get(c,0):+.3f}" for c in (60, 150, 300, "end")), "pairs", o["n"])
