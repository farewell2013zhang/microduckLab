"""robust.py: candidate robust YAW_SCALE_EST rule. Per camera row: all kept rows with raw turn 150..360 deg are anchors;
each gives pk (branch by current k); the row's sample = median pk over anchors (needs >= NA anchors), weight = median turn^2.
Samples kept: last KEEP only. Start when >= NS samples and one anchor turn >= 300 deg. Deadband DEAD, clamp 0.1."""
import math, statistics
from ye_rust import wrap, interp, Q
P = dict(dw=1.0, lo=150, hi=360, NA=3, KEEP=150, NS=5, big=300, dead=0.015)
def est(T, RAW, cam, trace=None, TRU=None, **kw):
    p = dict(P); p.update(kw)
    k = 0.0; hist = []; samp = []; bigv = 0.0; ks = []
    for row in cam:
        t, s4, c4, w = row[:4]
        if w < 2 or math.hypot(s4, c4) / w < 0.3: continue
        raw = interp(T, RAW, t)
        if raw is None: continue
        phi = math.atan2(s4, c4) / 4
        r0 = interp(T, RAW, t - 0.3); r1 = interp(T, RAW, t)
        if r0 is None or r1 is None: continue
        om = (r1 - r0) / 0.3
        hist = [h for h in hist if t - h[0] <= 15]
        pks = []; turns = []
        for h in hist:
            draw = raw - h[2]
            if abs(om - h[3]) > p['dw']: continue
            if not (math.radians(p['lo']) <= abs(draw) <= math.radians(p['hi'])): continue
            base = draw / (1 + k); off = wrap(-(phi - h[1]) - base, Q)
            if abs(off) < 0.1 * abs(base) + math.radians(3):
                dt = base + off; pks.append((draw - dt) / dt); turns.append(abs(dt))
        if len(pks) >= p['NA']:
            samp.append((statistics.median(pks), statistics.median(turns) ** 2)); bigv = max(bigv, max(turns))
            samp = samp[-p['KEEP']:]
            if len(samp) >= p['NS'] and bigv >= math.radians(p['big']):
                v = sorted(samp); half = sum(q[1] for q in v) / 2; acc = 0
                for q in v:
                    acc += q[1]
                    if acc >= half:
                        k = 0.0 if abs(q[0]) < p['dead'] else max(-0.1, min(0.1, q[0])); break
        hist.append((t, phi, raw, om)); ks.append((t, k))
    return ks, [], []
