"""t61/plan61.py TAG [DUR_s] = t60/plan60.py with SMOOTH animal motion (T61, smooth-mover rule): every body yaw / pitch / speed change is a
smooth transition (Hann kernel: body yaw / pitch 0.15 s bird, 0.2 s squirrel; wing fold<->flap blend, head, tail 0.05 s); hops use a smoothstep
position profile (speed 0 at both ends); squirrel dashes and bird take-offs ramp speed from 0 (raised cosine 0.15 / 0.25 s); bounding height and
pitch oscillation scale with the dash speed. Wing beats (12-14 Hz), hop durations, dash speeds unchanged. The random draws are the SAME as
plan60 (same seeds -> same yards, cameras, animal schedules). Extra state column 'fold' (1 folded .. 0 flapping) read by bk61.py.
Original docstring: t60/plan60.py TAG [DUR_s] : plan of one BACKYARD sequence (design 055 section 106) -> t60/plan/TAG.json + TAG.npz
Everything that moves is decided here (numpy only), Blender (bk60.py) only builds and draws it.
  camera : the twin robot's head camera trajectory cut from a twin recording (STILL t54d s275, PEER t54e s276, WALK t54a s270 / t54b s271):
           TRUE pose Rt/Ct (rendered, after a rigid move into the yard) and the twin SENSOR-MODEL pose Re/Ce (kept in the twin's own frame,
           only relative poses are used by the detector), frame times = the twin's (16.7 fps).
  layout : fenced yard 16 x 12 m, patio / gravel path, mulch beds, 1-3 trees, shrubs, ornamental grass tufts, pots, stones, bench, ball,
           lawn blades near the camera path (geometry, sway), all footprints clear of the camera path.
  wind   : gust strength g(t) and direction per frame (mild / gusty).
  animals: bird (fly-in + land, hop sequences with pauses / pecks / turns, take-off + fly-out, flies off when the robot comes within 0.9 m)
           and squirrel (enter running, dash-stop-dash with bounding gait, tail flicks, sit-ups, exit); per frame x y z yaw pitch roll wing head tail vis.
  leaves : falling leaf cards (flutter + tumble + wind drift, then lie on the ground)."""
import sys, os, json
import numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = os.environ.get('T60D', f'{N}/t61')   # t61 output (plan/)
# tag: seed, behaviour, wind, animals (in session order), leaves, twin source window start (s)
SEQ = dict(
    y61a_l_s601=dict(beh='STILL', wind='mild', animals=['bird', 'bird', 'bird'], leaves=0, src=('t54d_l_s275', 40.0)),
    y61b_l_s602=dict(beh='STILL', wind='gusty', animals=['squirrel', 'squirrel'], leaves=1, src=('t54d_l_s275', 200.0)),
    y61c_l_s603=dict(beh='PEER', wind='mild', animals=['bird', 'squirrel', 'bird'], leaves=0, src=('t54e_l_s276', 60.0)),
    y61d_l_s604=dict(beh='PEER', wind='gusty', animals=[], leaves=1, src=('t54e_l_s276', 250.0)),
    y61e_l_s605=dict(beh='WALK', wind='mild', animals=['bird', 'bird', 'bird'], leaves=0, src=('t54a_l_s270', 433.8)),
    y61f_l_s606=dict(beh='WALK', wind='gusty', animals=['squirrel', 'squirrel', 'squirrel'], leaves=0, src=('t54b_l_s271', 590.0)),
    y61g_l_s607=dict(beh='STILL', wind='gusty', animals=[], leaves=0, src=('t54d_l_s275', 400.0)),
    y61h_l_s608=dict(beh='PEER', wind='mild', animals=['bird', 'bird'], leaves=1, src=('t54e_l_s276', 420.0)),
)
XL, YL = 8.0, 6.0   # fence half sizes
NA = 11             # animal state columns (t61: + fold)
COLS = ['x', 'y', 'z', 'yaw', 'pitch', 'roll', 'wing', 'head', 'tail', 'vis', 'fold']
# t61 raw key rows (composed into COLS by compose()): x y z yawB pitchB roll flap wosc wamp headB tail vis pamp posc
RX, RY, RZ, RYAW, RPIT, RROL, RFLAP, RWOSC, RWAMP, RHEAD, RTAIL, RVIS, RPAMP, RPOSC = range(14)


def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def camera(tag, dur, rng):
    src, t0 = SEQ[tag]['src']; Z = np.load(f'{N}/diag45/out/{src}.pose45.npz')
    T = Z['sim_t']; i0 = int(np.searchsorted(T, t0)); i1 = int(np.searchsorted(T, T[i0] + dur))
    sl = slice(i0, i1); Rt, Ct, Re, Ce = Z['Rt'][sl], Z['Ct'][sl], Z['Re'][sl], Z['Ce'][sl]; Tc = T[sl] - T[i0]
    f = Rt[0][:, 2]; yf = np.arctan2(f[1], f[0]); beh = SEQ[tag]['beh']
    if beh in ('STILL', 'PEER'):
        P0 = np.array([-6.3 + rng.uniform(-0.4, 0.4), -4.3 + rng.uniform(-0.4, 0.4)])
        psi = np.arctan2(-P0[1], -P0[0]) + np.radians(rng.uniform(-20, 20))
        Rg = Rz(psi - yf); Cy = (Ct - Ct[0]) @ Rg.T; Cy[:, :2] += P0; Cy[:, 2] = Ct[:, 2]
    else:
        best = None
        for psi in np.radians(np.arange(0, 360, 10)):
            Rg = Rz(psi - yf); Cy = (Ct - Ct[0]) @ Rg.T
            lo, hi = Cy[:, :2].min(0), Cy[:, :2].max(0); P = -(lo + hi) / 2 + np.array([rng.uniform(-1, 1), rng.uniform(-1, 1)])
            s = Cy[0, :2] + P; dirv = np.array([np.cos(psi), np.sin(psi)])
            # prefer a start view looking into the yard (lots of yard ahead)
            ahead = min((XL - s[0]) / dirv[0] if dirv[0] > 1e-6 else ((-XL - s[0]) / dirv[0] if dirv[0] < -1e-6 else 99),
                        (YL - s[1]) / dirv[1] if dirv[1] > 1e-6 else ((-YL - s[1]) / dirv[1] if dirv[1] < -1e-6 else 99))
            if best is None or ahead > best[0]: best = (ahead, psi, P)
        _, psi, P = best; Rg = Rz(psi - yf); Cy = (Ct - Ct[0]) @ Rg.T; Cy[:, :2] += P; Cy[:, 2] = Ct[:, 2]
    Ry = np.einsum('ij,njk->nik', Rg, Rt)
    return dict(T=Tc, R=Ry, C=Cy, Rt=Rt, Ct=Ct, Re=Re, Ce=Ce, src=src, i0=i0)


def fwd_h(cam, i):
    f = cam['R'][i][:, 2]; return np.arctan2(f[1], f[0])


def ground_pt(cam, i, d, az):
    a = fwd_h(cam, i) + az; return cam['C'][i, :2] + d * np.array([np.cos(a), np.sin(a)])


def view_frac(cam, i, p, span=160, m=25):
    """fraction of frames i..i+span (every 4th) in which ground point p (z 0.05) projects inside the image with margin m"""
    R, C = cam['R'], cam['C']; js = np.arange(i, min(i + span, len(R)), 4); X = np.einsum('nji,nj->ni', R[js], np.r_[p, 0.05] - C[js])
    ok = X[:, 2] > 0.3; u = 434.56 * X[:, 0] / np.maximum(X[:, 2], 1e-3) + 179.5; v = 434.56 * X[:, 1] / np.maximum(X[:, 2], 1e-3) + 319.5
    vis = ok & (u > m) & (u < 360 - m) & (v > m) & (v < 640 - m)
    for k in np.nonzero(vis)[0]:   # occlusion by object footprints (cylinder x y r h) on the ray camera -> point
        c = C[js[k]]; q = np.r_[p, 0.08]
        for x, y, r, h in cam.get('foot', []):
            d = q[:2] - c[:2]; L2 = d @ d; s = np.clip(((np.array([x, y]) - c[:2]) @ d) / max(L2, 1e-9), 0, 1)
            if s < 0.98 and np.hypot(*(c[:2] + s * d - [x, y])) < r * 0.9 and c[2] + s * (q[2] - c[2]) < h: vis[k] = False; break
    return float(vis.mean())


def best_ground(cam, i, rng, foot, dlo, dhi, az=0.3, n=80, span=160):
    if cam.get('beh') == 'WALK': az, n = np.pi, 300   # walking + head tracking turns a lot: search the whole circle for a spot that stays in view
    best = None
    for _ in range(n):
        p = ground_pt(cam, i, rng.uniform(dlo, dhi), rng.uniform(-az, az))
        if not inside(p, 0.6) or not all(np.hypot(p[0] - x, p[1] - y) > r + 0.1 for x, y, r, *_ in foot): continue
        sc_ = view_frac(cam, i, p, span) + rng.uniform(0, 0.05)
        if best is None or sc_ > best[0]: best = (sc_, p)
    return best[1] if best else ground_pt(cam, i, 2.0, 0.0)


def inside(p, m=0.5): return abs(p[0]) < XL - m and abs(p[1]) < YL - m


# ------------------------------------------------------------------ layout
def layout(cam, rng):
    path = cam['C'][::10, :2]; objs = []; foot = []   # foot: (x, y, r)
    def free(p, r, clear=0.45):
        if not inside(p, r + 0.15): return False
        if np.min(np.linalg.norm(path - p, axis=1)) < r + clear: return False
        return all(np.hypot(p[0] - x, p[1] - y) > r + rr + 0.1 for x, y, rr, *_ in foot)
    def put(kind, r, tries=200, near=None, clear=0.45, **kw):
        for _ in range(tries):
            if near is None: p = np.array([rng.uniform(-XL, XL), rng.uniform(-YL, YL)])
            else: p = near()
            if free(p, r, clear):
                hh = dict(tree=9.0, shrub=kw.get('h', 0.8), tuft=kw.get('h', 0.5), pot=kw.get('h', 0.3) + 0.25, stone=0.6 * r, bench=0.8, ball=2 * r).get(kind, 0.5)
                foot.append((p[0], p[1], r, hh)); objs.append(dict(kind=kind, x=float(p[0]), y=float(p[1]), r=float(r), **kw)); return True
        return False
    c0 = cam['C'][0, :2]; beh = cam['beh']
    ground = []   # flat ground patches (static): patio around a standing robot, gravel path for a walk
    if beh in ('STILL', 'PEER'):
        ground.append(dict(kind='patio', x=float(c0[0]), y=float(c0[1]), sx=3.2, sy=3.2, yaw=float(rng.uniform(0, np.pi / 2)), tex='patterned_paving' if rng.random() < .5 else 'rectangular_paving'))
    else:
        a = rng.uniform(0, np.pi); ground.append(dict(kind='path', x=float(c0[0]), y=float(c0[1]), sx=14.0, sy=0.9, yaw=float(a), tex='gravel'))
    # mulch beds along two fence sides (the ones the camera faces)
    f = np.array([np.cos(fwd_h(cam, 0)), np.sin(fwd_h(cam, 0))]); beds = []
    if f[0] > 0: beds.append(dict(kind='bed', x=XL - 0.7, y=0.0, sx=1.4, sy=2 * YL - 0.4, yaw=0.0))
    else: beds.append(dict(kind='bed', x=-XL + 0.7, y=0.0, sx=1.4, sy=2 * YL - 0.4, yaw=0.0))
    if f[1] > 0: beds.append(dict(kind='bed', x=0.0, y=YL - 0.7, sx=2 * XL - 0.4, sy=1.4, yaw=0.0))
    else: beds.append(dict(kind='bed', x=0.0, y=-YL + 0.7, sx=2 * XL - 0.4, sy=1.4, yaw=0.0))
    ground += beds
    inview = lambda dlo, dhi, az=0.5: (lambda: ground_pt(cam, 0, rng.uniform(dlo, dhi), rng.uniform(-az, az)))
    nt = int(rng.integers(1, 4))
    for k in range(nt):
        put('tree', rng.uniform(0.12, 0.2) * 2.5, near=inview(3.5, 9.0, 0.6) if k == 0 else None, clear=1.5,
            h=float(rng.uniform(2.2, 3.4)), crown=float(rng.uniform(1.0, 1.7)), trunk=float(rng.uniform(0.07, 0.16)), bark=str(rng.choice(['bark_brown_02', 'bark_platanus'])))
    bedpt = lambda: (lambda b: np.array([b['x'] + rng.uniform(-.45, .45) * b['sx'], b['y'] + rng.uniform(-.45, .45) * b['sy']]))(beds[int(rng.integers(len(beds)))])
    for k in range(int(rng.integers(5, 9))):
        put('shrub', rng.uniform(0.3, 0.7), near=bedpt if k % 3 else inview(1.8, 6.0), h=float(rng.uniform(0.5, 1.2)))
    for k in range(int(rng.integers(6, 12))):
        put('tuft', rng.uniform(0.12, 0.28), near=bedpt if k % 2 else inview(1.0, 5.0), h=float(rng.uniform(0.3, 0.65)))
    for k in range(int(rng.integers(2, 5))):
        put('pot', rng.uniform(0.12, 0.2), near=inview(1.0, 5.0), h=float(rng.uniform(0.2, 0.4)))
    for k in range(int(rng.integers(3, 8))):
        put('stone', rng.uniform(0.08, 0.3), near=inview(0.8, 6.0) if k % 2 == 0 else None, h=0.0, tex=str(rng.choice(['mossy_rock', 'dark_rock'])))
    if rng.random() < 0.7: put('bench', 0.7, near=inview(2.5, 7.0), yaw=float(rng.uniform(0, np.pi)))
    if rng.random() < 0.6: put('ball', 0.11, near=inview(1.0, 5.0))
    # lawn blades: within 6 m of the camera path, density 420 / m2 near falling to 60 at 6 m; not on patio / path / beds / footprints
    nb = 0; bl = []
    lo = np.maximum(path.min(0) - 6.5, [-XL, -YL]); hi = np.minimum(path.max(0) + 6.5, [XL, YL])
    cand = rng.uniform(lo, hi, size=(int(np.prod(hi - lo) * 420), 2))
    dd = np.min(np.linalg.norm(cand[:, None, :] - path[None, ::3, :], axis=2), axis=1)
    keep = rng.random(len(cand)) < np.clip(np.interp(dd, [0, 2, 6], [1.0, 0.55, 0.15]), 0, 1) * (dd < 6.5) * (dd > 0.08)
    cand = cand[keep]
    def ingr(p, g, m=0.0):
        c, s = np.cos(-g['yaw']), np.sin(-g['yaw']); q = p - [g['x'], g['y']]; u = q[:, 0] * c - q[:, 1] * s; v = q[:, 0] * s + q[:, 1] * c
        return (np.abs(u) < g['sx'] / 2 + m) & (np.abs(v) < g['sy'] / 2 + m)
    ok = np.ones(len(cand), bool)
    for g in ground: ok &= ~ingr(cand, g, 0.02)
    for x, y, r, *_ in foot: ok &= np.hypot(cand[:, 0] - x, cand[:, 1] - y) > r * 0.8
    cand = cand[ok][:36000]
    blades = np.c_[cand, rng.uniform(0.035, 0.08, len(cand)), rng.uniform(0, 2 * np.pi, len(cand))].astype(np.float32)
    return objs, ground, foot, blades


# ------------------------------------------------------------------ wind
def wind(T, level, rng):
    n = len(T); g = np.zeros(n)
    for _ in range(4):
        f, ph, a = rng.uniform(0.05, 0.4), rng.uniform(0, 2 * np.pi), rng.uniform(0.05, 0.15)
        g += a * np.sin(2 * np.pi * f * T + ph)
    if level == 'mild': g = 0.7 + g
    else:
        g = 1.0 + 2 * g; t = rng.uniform(2, 8)
        while t < T[-1]:
            pk, rise, dec = rng.uniform(1.8, 3.2), rng.uniform(0.6, 1.5), rng.uniform(1.5, 3.5)
            x = T - t; g += pk * np.where(x < 0, np.exp(-(x / rise) ** 2 * 3), np.exp(-x / dec)) * (x > -2 * rise)
            t += rng.uniform(5, 14)
    d0 = rng.uniform(0, 2 * np.pi); wd = d0 + np.radians(20) * np.sin(2 * np.pi * T / rng.uniform(25, 50) + rng.uniform(0, 6))
    return np.clip(g, 0.1, None).astype(np.float32), wd.astype(np.float32)


# ------------------------------------------------------------------ animals
def smooth_path(P, ts, T):
    """piecewise-linear key positions P at times ts -> per frame (n, 3) by C1 cubic (Catmull-Rom-ish via np.interp of smoothstepped params)"""
    out = np.zeros((len(T), P.shape[1]))
    for k in range(P.shape[1]): out[:, k] = np.interp(T, ts, P[:, k])
    return out


class Track:
    def __init__(self, T): self.T = T; self.A = np.zeros((len(T), NA)); self.A[:, 2] = -20.0   # hidden: far below ground
    def keys(self): pass


def R(x, y, z, yaw, pitch=0.0, flap=0.0, wosc=0.0, wamp=1.0, head=0.0, tail=0.3, pamp=0.0, posc=0.0):
    """t61 raw key row (see RX..RPOSC)"""
    return [x, y, z, yaw, pitch, 0.0, flap, wosc, wamp, head, tail, 1.0, pamp, posc]


def sstep(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)


def ramp_profile(Td, tr, dt):
    """speed profile on [0, Td): raised-cosine ramp up over tr, plateau, ramp down over tr -> (s grid, normalised distance e(s), speed share)"""
    s = np.arange(0, Td, dt); tr = min(tr, Td / 2)
    v = np.ones_like(s); up = s < tr; dn = s > Td - tr
    v[up] = 0.5 * (1 - np.cos(np.pi * s[up] / tr)); v[dn] = 0.5 * (1 - np.cos(np.pi * (Td - s[dn]) / tr))
    e = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]))]); e /= max(e[-1] + 0.5 * v[-1], 1e-9)
    return s, e, v


def bird(cam, T, ts, rng, foot):
    """one bird visit starting at ts; returns (frames, state rows) as a list of (t, row) keys densely sampled at 100 Hz (t61: raw rows R())"""
    dt = 0.01; rows = []; t = ts
    i = int(np.searchsorted(T, ts)); i = min(i, len(T) - 1)
    d = rng.choice([rng.uniform(0.7, 1.4), rng.uniform(1.4, 3.0), rng.uniform(3.0, 5.5)], p=[0.2, 0.45, 0.35])
    L = best_ground(cam, i, rng, foot, d * 0.8, d * 1.2, 0.28, span=250)
    fh = fwd_h(cam, i); side = 1 if rng.random() < 0.5 else -1
    S = np.r_[L + 3.5 * np.array([np.cos(fh + side * 1.3), np.sin(fh + side * 1.3)]) + rng.uniform(-1, 1, 2), rng.uniform(1.6, 2.6)]
    E = np.r_[L, 0.0]; v = rng.uniform(3.0, 4.5); Tf = np.linalg.norm(S - E) / v * 1.3
    # fly-in (already flying at the start): ease-out, flare at the end (pitch + wing amplitude change smoothed in compose)
    for s in np.arange(0, Tf, dt):
        u = s / Tf; e = 1 - (1 - u) ** 2.2; p = S + (E - S) * e; p[2] = S[2] * (1 - e) ** 1.5
        yaw = np.arctan2(E[1] - S[1], E[0] - S[0])
        rows.append((t + s, R(p[0], p[1], p[2], yaw, pitch=-0.25 * (u > 0.85), flap=1.0, wosc=np.sin(2 * np.pi * 12 * s), wamp=1.0 if u < 0.85 else 1.3)))
    t += Tf; pos = E.copy(); yaw = np.arctan2(E[1] - S[1], E[0] - S[0]); tg = rng.uniform(5, 20); tend = t + tg
    while t < tend:
        # pause with pecks / looks / turns (turns and pecks become smooth transitions in compose)
        pz = rng.choice([rng.uniform(0.25, 0.8), rng.uniform(0.8, 3.0)], p=[0.55, 0.45]); s = 0.0
        pecks = sorted(rng.uniform(0, pz, int(rng.integers(0, 3))))
        if rng.random() < 0.35: yaw += rng.uniform(-1.6, 1.6)
        while s < pz:
            hd = -0.9 if any(0 <= s - pk < 0.15 for pk in pecks) else 0.15 * np.sin(2 * np.pi * 0.7 * (t + s))
            rows.append((t + s, R(pos[0], pos[1], 0, yaw, head=hd, tail=0.3 + 0.1 * np.sin(2 * np.pi * 2 * (t + s))))); s += dt
        t += pz
        cpos = cam['C'][min(int(np.searchsorted(T, t)), len(T) - 1), :2]
        if np.hypot(*(pos[:2] - cpos)) < 0.9: break   # too close to the robot: fly off
        for _h in range(int(rng.integers(1, 5))):
            hl = rng.uniform(0.06, 0.15); hdur = rng.uniform(0.12, 0.18); yaw += rng.uniform(-0.5, 0.5)
            dirv = np.array([np.cos(yaw), np.sin(yaw), 0]); a = pos.copy(); b = pos + hl * dirv
            inow = min(int(np.searchsorted(T, t)), len(T) - 1)
            hid = view_frac(cam, inow, b[:2], span=1) == 0 and view_frac(cam, inow, pos[:2], span=1) > 0 and rng.random() < 0.85   # mostly stay in sight
            if hid or not inside(b[:2], 0.6) or np.hypot(*(b[:2] - L)) > 1.0 or np.hypot(*(b[:2] - cpos)) < 0.7:
                yaw += np.pi; continue
            for s in np.arange(0, hdur, dt):
                u = s / hdur; p = a + (b - a) * sstep(u); p[2] = 0.045 * 4 * u * (1 - u)   # t61: speed 0 at take-off and landing of the hop
                rows.append((t + s, R(p[0], p[1], p[2], yaw)))
            pos = b; t += hdur
            gp = rng.uniform(0.0, 0.12); rows.append((t, R(pos[0], pos[1], 0, yaw))); t += gp
    # take off away from the robot: speed ramps from 0 (t61), height ramps from the ground
    cpos = cam['C'][min(int(np.searchsorted(T, t)), len(T) - 1), :2]; aw = np.arctan2(pos[1] - cpos[1], pos[0] - cpos[0]) + rng.uniform(-1.0, 1.0)
    v = rng.uniform(3.0, 5.0); Tt = 7.0 / v
    ss = np.arange(0, Tt, dt); sp = v * np.minimum(1, 0.4 + 1.5 * ss / Tt) * 0.5 * (1 - np.cos(np.pi * np.minimum(ss / 0.25, 1)))
    dist = np.concatenate([[0.0], np.cumsum(0.5 * (sp[1:] + sp[:-1]) * dt)])
    for s, dd in zip(ss, dist):
        p = np.r_[pos[:2] + dd * np.array([np.cos(aw), np.sin(aw)]), min(3.0, 0.55 * dd + 0.1 * sstep(s / 0.15))]
        rows.append((t + s, R(p[0], p[1], p[2], aw, pitch=-0.3, flap=1.0, wosc=np.sin(2 * np.pi * 14 * s))))
    t += Tt
    return rows, t


def squirrel(cam, T, ts, rng, foot):
    dt = 0.01; rows = []; t = ts; i = min(int(np.searchsorted(T, ts)), len(T) - 1)
    side = 1 if rng.random() < 0.5 else -1
    pts = [ground_pt(cam, i, rng.uniform(2.5, 5.5), side * rng.uniform(0.75, 1.0))]
    for k in range(int(rng.integers(2, 5))):
        pts.append(best_ground(cam, min(i + 30 * (k + 1), len(T) - 1), rng, foot, 1.0, 5.5, 0.28, span=90))
    pts.append(ground_pt(cam, i, rng.uniform(2.5, 6.0), -side * rng.uniform(0.75, 1.0)))
    pts = [np.clip(p, [-XL + 0.3, -YL + 0.3], [XL - 0.3, YL - 0.3]) for p in pts]
    yaw = 0.0
    for k in range(len(pts) - 1):
        a, b = pts[k], pts[k + 1]; Ld = np.hypot(*(b - a)); v = rng.uniform(1.5, 3.0); yaw = np.arctan2(b[1] - a[1], b[0] - a[0])
        ramp = 0.15; Td = Ld / v + ramp; fg = rng.uniform(3.0, 4.2)
        # t61: speed from 0 (raised-cosine ramps of 0.15 s; plateau speed = v); bound height / pitch swing scale with the speed
        sg, eg, vg = ramp_profile(Td, ramp, dt)
        for s, e, vs in zip(sg, eg, vg):
            p = a + (b - a) * e; ph = np.pi * fg * s; z = 0.05 * abs(np.sin(ph)) * vs
            rows.append((t + s, R(p[0], p[1], z, yaw, pamp=0.25 * vs, posc=np.cos(2 * ph), tail=0.6 + 0.3 * np.sin(2 * ph))))
        t += Td
        if k == len(pts) - 2: break
        st = rng.uniform(1.0, 5.0); s = 0.0; sit = rng.random() < 0.4
        fl = sorted(rng.uniform(0, st, int(rng.integers(0, 4))))
        while s < st:
            tail = 1.0 + (0.5 * np.sin(2 * np.pi * 4 * s) if any(0 <= s - f0 < 0.5 for f0 in fl) else 0)
            pitch = -0.9 if sit and 0.3 < s < st - 0.3 else 0.0
            rows.append((t + s, R(b[0], b[1], 0, yaw + 0.2 * np.sin(2 * np.pi * 0.3 * s), pitch=pitch, head=0.3 * np.sin(2 * np.pi * 0.5 * s), tail=tail))); s += dt
        t += st
    return rows, t


def hann_smooth(x, w, dt=0.01):
    """smooth a 100 Hz signal with a Hann kernel of total width w s (a step becomes a smooth transition of ~w)"""
    n = max(3, int(round(w / dt)) | 1); k = np.hanning(n + 2)[1:-1]; k /= k.sum(); h = n // 2
    return np.convolve(np.pad(x, h, mode='edge'), k, mode='valid')


SMW = dict(bird=dict(yaw=0.15, pitch=0.15, fast=0.05), squirrel=dict(yaw=0.2, pitch=0.2, fast=0.05))


def compose(kind, tk, V):
    """t61: raw key rows -> 100 Hz uniform grid -> smoothed state columns COLS (x y z yaw pitch roll wing head tail vis fold)"""
    tu = np.arange(tk[0], tk[-1] + 1e-9, 0.01)
    U = np.stack([np.interp(tu, tk, np.unwrap(V[:, c]) if c == RYAW else V[:, c]) for c in range(V.shape[1])], 1)
    w = SMW[kind]; out = np.zeros((len(tu), NA))
    out[:, 0:3] = U[:, RX:RZ + 1]
    out[:, 3] = hann_smooth(U[:, RYAW], w['yaw'])
    out[:, 4] = hann_smooth(U[:, RPIT], w['pitch']) + hann_smooth(U[:, RPAMP], w['pitch']) * U[:, RPOSC]
    flap = np.clip(hann_smooth(U[:, RFLAP], w['fast']), 0, 1)
    out[:, 6] = hann_smooth(U[:, RWAMP], w['fast']) * U[:, RWOSC]    # flap angle (bk61 blends it with the folded pose by 'fold')
    out[:, 7] = hann_smooth(U[:, RHEAD], w['fast']); out[:, 8] = hann_smooth(U[:, RTAIL], w['fast'])
    out[:, 9] = 1.0; out[:, 10] = 1.0 - flap
    return tu, out


def animals(cam, T, kinds, rng, foot):
    tracks = []; tend = T[-1]; nslot = max(1, len(kinds)); t = rng.uniform(4, 8)
    for k, kind in enumerate(kinds):
        A = np.zeros((len(T), NA)); A[:, 2] = -20.0
        rows, t1 = (bird if kind == 'bird' else squirrel)(cam, T, t, rng, foot)
        tk = np.array([r[0] for r in rows]); V = np.array([r[1] for r in rows])
        o = np.argsort(tk, kind='stable'); tk, V = tk[o], V[o]
        tu, U = compose(kind, tk, V)
        m = (T >= tu[0]) & (T <= tu[-1])
        for c in range(NA): A[m, c] = np.interp(T[m], tu, U[:, c])
        A[m, 9] = 1
        tracks.append(dict(kind=kind, A=A.astype(np.float32), t0=float(tk[0]), t1=float(tk[-1]), tu=tu, U=U.astype(np.float32)))
        gap = (tend - t1) / max(1, len(kinds) - k) * rng.uniform(0.3, 0.8)
        t = t1 + max(4.0, gap)
        if t > tend - 8: break
    return tracks


# ------------------------------------------------------------------ leaves
def leaves(cam, T, rng, wg, wd, rate=1.4, K=160):
    n = len(T); P = np.zeros((n, K, 3), np.float32); P[:, :, 2] = -20.0; Rm = np.tile(np.eye(3, dtype=np.float32), (n, K, 1, 1))
    t_sp = np.sort(rng.uniform(0, T[-1] - 1, min(K, int(rate * T[-1]))))
    for k, ts in enumerate(t_sp):
        i = int(np.searchsorted(T, ts)); p0 = np.r_[ground_pt(cam, i, rng.uniform(0.8, 5.0), rng.uniform(-0.5, 0.5)), rng.uniform(2.2, 3.2)]
        vf = rng.uniform(0.45, 1.0); A = rng.uniform(0.06, 0.2); fq = rng.uniform(0.6, 1.4); ph = rng.uniform(0, 6.3)
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax); w = rng.uniform(2, 7); drift = rng.uniform(0.15, 0.5)
        p = p0.copy(); landed = None
        for j in range(i, n):
            dtj = T[j] - T[j - 1] if j > i else 0.0
            if landed is None:
                sw = A * np.sin(2 * np.pi * fq * (T[j] - ts) + ph)
                p = p + np.r_[drift * wg[j] * np.cos(wd[j]), drift * wg[j] * np.sin(wd[j]), -vf] * dtj
                q = p + np.r_[sw * np.cos(wd[j] + 1.57), sw * np.sin(wd[j] + 1.57), 0]
                ang = w * (T[j] - ts); K_ = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                R = np.eye(3) + np.sin(ang) * K_ + (1 - np.cos(ang)) * K_ @ K_
                if q[2] <= 0.004: landed = (np.r_[q[:2], 0.004], Rz(rng.uniform(0, 6.3)))
                else: P[j, k] = q; Rm[j, k] = R
            if landed is not None: P[j, k] = landed[0]; Rm[j, k] = landed[1]
    return P, Rm


def main(tag, dur):
    seed = int(tag.split('_s')[-1]); rng = np.random.default_rng([seed, 60]); cfg = SEQ[tag]
    cam = camera(tag, dur, rng); cam['beh'] = cfg['beh']; T = cam['T']
    objs, ground, foot, blades = layout(cam, rng); cam['foot'] = foot
    wg, wd = wind(T, cfg['wind'], rng)
    tr = animals(cam, T, cfg['animals'], rng, foot)
    LP, LR = leaves(cam, T, rng, wg, wd) if cfg['leaves'] else (np.zeros((len(T), 0, 3), np.float32), np.zeros((len(T), 0, 3, 3), np.float32))
    sun = dict(az=float(rng.uniform(0, 2 * np.pi)), el=float(rng.uniform(np.radians(25), np.radians(60))), strength=float(rng.uniform(3.0, 4.5)),
               hdri=str(rng.choice(['kloofendal_48d_partly_cloudy_puresky', 'meadow_2'])), hdri_rot=float(rng.uniform(0, 2 * np.pi)))
    os.makedirs(f'{D}/plan', exist_ok=True)
    json.dump(dict(tag=tag, seed=seed, cfg=cfg, dur=dur, n=len(T), objs=objs, ground=ground, sun=sun, src=cam['src'], src_i0=cam['i0'],
                   animals=[dict(kind=t['kind'], t0=t['t0'], t1=t['t1']) for t in tr], wind_level=cfg['wind'], XL=XL, YL=YL, cols=COLS),
              open(f'{D}/plan/{tag}.json', 'w'), indent=1)
    np.savez_compressed(f'{D}/plan/{tag}.npz', T=T, R=cam['R'], C=cam['C'], Rt=cam['Rt'], Ct=cam['Ct'], Re=cam['Re'], Ce=cam['Ce'], wg=wg, wd=wd,
                        blades=blades, LP=LP, LR=LR, AN=np.array([t['A'] for t in tr]).reshape(len(tr), len(T), NA) if tr else np.zeros((0, len(T), NA), np.float32))
    print(tag, 'frames', len(T), 'objs', len(objs), 'blades', len(blades), 'animals', [(t['kind'], round(t['t0'], 1), round(t['t1'], 1)) for t in tr],
          'leaves', LP.shape[1], 'wind mean/max', round(float(wg.mean()), 2), round(float(wg.max()), 2))


if __name__ == '__main__':
    tags = [a for a in sys.argv[1:] if a in SEQ] or list(SEQ)
    dur = float([a for a in sys.argv[1:] if a not in SEQ][0]) if any(a not in SEQ for a in sys.argv[1:]) else 90.0
    for t in tags: main(t, dur)
