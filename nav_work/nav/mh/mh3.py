# mh3.py WIN CONF GATE GAIN: closed loop. Every 1 m: window of WIN m of per-frame wall angles in the CORRECTED frame;
# if conf >= CONF and |offset from the map axis| <= GATE deg, correction += GAIN * offset. Reports the corrected
# heading error over the run (vs truth) and the uncorrected one. Map axis = first window's angle (in the test we
# take it exact, as the map would hold it after the first room).
import json, sys, math, numpy as np
exec(open('mh2.py').read().split('rng = np.random')[0].replace("D, RW, WIN, STEP = 2.0, 1.0, float(sys.argv[1]), 1.0", ""))
D, RW = 2.0, 1.0
WIN, CONF, GATE, GAIN = map(float, sys.argv[1:5]); STEP = 1.0
RATE = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0  # gate grows RATE deg per metre since the last accepted correction, cap 40
rng = np.random.default_rng(1); res = []
for s in (8, 9, 10, 11, 13, 14):
    R = [json.loads(l) for l in open(f'../mc_s{s}_L3.jsonl') if l.startswith('{"d_odom')]
    t = np.array([r['truth'] for r in R]); od = np.zeros_like(t); od[0] = t[0]; travel = [0.0]
    for k in range(1, len(t)):
        c, s_ = math.cos(-t[k-1, 2]), math.sin(-t[k-1, 2]); dx, dy = t[k, 0] - t[k-1, 0], t[k, 1] - t[k-1, 1]
        lx, ly = c * dx - s_ * dy, s_ * dx + c * dy; dth = (t[k, 2] - t[k-1, 2] + math.pi) % (2 * math.pi) - math.pi
        dl = math.hypot(lx, ly); travel.append(travel[-1] + dl); h = od[k-1, 2]
        od[k] = [od[k-1, 0] + math.cos(h) * lx - math.sin(h) * ly, od[k-1, 1] + math.sin(h) * lx + math.cos(h) * ly,
                 h + dth + math.radians(D) * dl + math.radians(RW) * math.sqrt(dl) * rng.standard_normal()]
    travel = np.array(travel)
    terr = np.degrees((od[:, 2] - t[:, 2] + math.pi) % (2 * math.pi) - math.pi)
    ang = []
    for k, r in enumerate(R):
        zh = (r.get('mcl') or {}).get('zh') or []
        for a in frame_dirs(np.array(zh)) if len(zh) >= 6 else []: ang.append((k, math.degrees(a + od[k, 2])))
    ang = np.array(ang); fk = ang[:, 0].astype(int)
    corr = np.zeros(len(t))  # correction applied from frame k on (deg)
    ref = w90(-terr[0]) * 0  # map axis: world axes are the house axes; first error is 0
    used = 0; last_k = 0; last_m = 0.0
    for m in np.arange(WIN, travel[-1], STEP):
        k1 = int(np.searchsorted(travel, m)); k0 = int(np.searchsorted(travel, m - WIN))
        corr[last_k:k1 + 1] = corr[last_k]; last_k = k1
        sel = (fk >= k0) & (fk <= k1)
        if sel.sum() < 30: continue
        A = np.radians(ang[sel, 1] - corr[fk[sel]])
        S, C = np.sin(4 * A).sum(), np.cos(4 * A).sum(); conf = math.hypot(S, C) / len(A)
        off = w90(math.degrees(math.atan2(S, C) / 4) - ref)
        if conf >= CONF and abs(off) <= min(40, GATE + RATE * (m - last_m)):
            corr[k1] = corr[k1] + GAIN * off; used += 1; last_m = m
    corr[last_k:] = corr[last_k]
    ce = np.abs((terr - corr + 180) % 360 - 180); ue = np.abs(terr)
    res.append(ce)
    print(f's{s}: corrections {used}; heading err corrected median {np.median(ce):.1f} p90 {np.percentile(ce,90):.1f} max {ce.max():.1f} | uncorrected median {np.median(ue):.0f} max {ue.max():.0f}')
E = np.concatenate(res); print(f'ALL corrected: median {np.median(E):.1f} p90 {np.percentile(E,90):.1f} p99 {np.percentile(E,99):.1f} max {E.max():.1f}')
