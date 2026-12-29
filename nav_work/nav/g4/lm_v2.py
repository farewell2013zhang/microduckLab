"""lm.py SEED...: landmark-bearing place recognition (Cartwright-Collett style) on the stored camera frames of the
full in-place spins (stepG_cam/sSEED, poses from nav/mc_sSEED_L1.jsonl by wall time).
Landmarks = vertical colour edges that reach above the horizon (floor lines stay below it): per frame, pixels with
strong horizontal Lab gradient and |gx| > 2|gy|; columns whose vertical run of such pixels is >= MINRUN rows and
reaches above row HOR-20. Each edge: bearing (odometry heading + column angle, CCW positive), left/right mean Lab
(as seen looking at it), top row, bottom row (where it ends; if it meets the floor, range = 0.25 / tan(depression)).
Edges of one spin merged when within 1.5 deg and colours close; kept when seen in >= 2 frames.
Match spin q to spin s: every pair with both side colours within DE votes for rotation psi = b_s - b_q (1 deg bins,
+-2 deg window); score = edges agreeing with the best psi (each used once). Heading estimate psi vs truth
off_q - off_s. Writes lm_pairs.npz rows (seed, q, s, dist, score, n_q, n_s, psi_err_deg, second_best_score)."""
import sys, json, math, numpy as np, cv2, os
NAV = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
# GDATA=2 (2026-11-28): explore-run recordings (stepG_cam2/sSEED, ~8 Hz, poses + ToF from nav/g/gx_sSEED.jsonl);
# default 1 = the old step C spins (stepG_cam/sSEED + nav/mc_sSEED_L1.jsonl, the latter lost with the scratchpad)
GDATA = os.environ.get('GDATA', '1')
CAMD = lambda seed: f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam{GDATA if GDATA in ("2", "3") else ""}/s{seed}'
LOGF = lambda seed: f'{NAV}/g/gx{"3" if GDATA == "3" else ""}_s{seed}.jsonl' if GDATA in ('2', '3') else f'{NAV}/mc_s{seed}_L1.jsonl'
F = 180 / math.tan(math.radians(22.5)); HOR = 320; MINRUN = int(os.environ.get('MINRUN', '40')); DE = float(os.environ.get('DE', '14'))
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi


def frames(seed):
    CAM = CAMD(seed)
    R = [json.loads(l) for l in open(LOGF(seed)) if l.startswith('{"d_odom')]
    wall = np.array([r['wall'] for r in R])
    fr = []
    for n, w in (l.split() for l in open(f'{CAM}/index.txt')):
        k = int(np.argmin(abs(wall - float(w))))
        if abs(wall[k] - float(w)) < 0.2:
            fr.append((f'{CAM}/{n}.jpg', R[k]['truth'], R[k]['odom']))
    return fr


def spins(fr):
    P = np.array([t for _, t, _ in fr]); out = []; i = 0
    while i < len(fr):
        j = i; acc = 0
        while j + 1 < len(fr) and math.hypot(*(P[j + 1, :2] - P[i, :2])) < 0.3:
            acc += abs(wrap(P[j + 1, 2] - P[j, 2])); j += 1
        if acc >= 2 * math.pi * 0.9:
            out.append((i, j)); i = j
        i += 1
    return out


def edges(path, head):
    im = cv2.imread(path)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255; lab[..., 1:] -= 128
    gx = sum(np.abs(cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3)) for c in range(3))
    gy = sum(np.abs(cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3)) for c in range(3))
    v = (gx > 40) & (gx > 2 * gy)
    v = cv2.dilate(v.astype(np.uint8), np.ones((1, 3))) > 0  # +-1 column
    H, W = v.shape; out = []
    cols = []
    for c in range(14, W - 14):
        col = v[:, c]
        if col.sum() < MINRUN:
            continue
        # longest run
        d = np.diff(np.concatenate([[0], col.astype(np.int8), [0]]))
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        k = int(np.argmax(en - st))
        if en[k] - st[k] >= MINRUN and st[k] < HOR - 20:
            cols.append((c, st[k], en[k], en[k] - st[k]))
    # non-maximum: keep the longest run within +-6 columns
    cols.sort(key=lambda x: -x[3]); used = np.zeros(W, bool)
    for c, a, b, n in cols:
        if used[max(0, c - 6):c + 7].any():
            continue
        used[c] = True
        r0, r1 = a, min(b, HOR + 200)
        L = lab[r0:r1, c - 12:c - 3].reshape(-1, 3).mean(0); Rr = lab[r0:r1, c + 4:c + 13].reshape(-1, 3).mean(0)
        az = head - math.atan((c - (W - 1) / 2) / F)  # image right = clockwise
        # as seen: image left = CCW side
        out.append(dict(b=az, L=L, R=Rr, top=int(a), bot=int(b)))
    return out


def spin_marks(fr, a, b):
    raw = []
    for k in range(a, b + 1):
        raw += edges(fr[k][0], fr[k][2][2])
    raw.sort(key=lambda e: wrap(e['b']))
    M = []
    for e in raw:
        for m in M:
            if abs(wrap(m['b'] - e['b'])) < math.radians(1.5) and np.linalg.norm(m['L'] - e['L']) < DE and np.linalg.norm(m['R'] - e['R']) < DE:
                m['n'] += 1; m['bs'].append(e['b']); m['top'] = min(m['top'], e['top']); m['bot'] = max(m['bot'], e['bot'])
                break
        else:
            M.append(dict(e, n=1, bs=[e['b']]))
    out = []
    for m in M:
        if m['n'] >= 2:
            m['b'] = float(np.angle(np.mean(np.exp(1j * np.array(m['bs'])))))
            out.append(m)
    # distinct landmarks only (bees: salient isolated landmarks): drop an edge whose colour pair repeats >= UNIQ times
    # elsewhere in the spin (striped curtain, tiles)
    U = int(os.environ.get('UNIQ', '3'))
    if U > 0:
        keep = []
        for m in out:
            same = sum(1 for o in out if o is not m and np.linalg.norm(o['L'] - m['L']) < DE and np.linalg.norm(o['R'] - m['R']) < DE)
            if same < U:
                keep.append(m)
        out = keep
    return out


def match(Q, S):
    votes = []
    for i, q in enumerate(Q):
        for j, s in enumerate(S):
            if np.linalg.norm(q['L'] - s['L']) < DE and np.linalg.norm(q['R'] - s['R']) < DE:
                votes.append((wrap(s['b'] - q['b']), i, j))
    if not votes:
        return 0, None, 0
    ang = np.array([v[0] for v in votes])
    best = (0, None)
    scores = []
    for c in np.radians(np.arange(-180, 180, 1.0)):
        sel = [v for v, a in zip(votes, ang) if abs(wrap(a - c)) <= math.radians(2)]
        ui, uj = set(), set()
        for _, i, j in sel:
            if i not in ui and j not in uj:
                ui.add(i); uj.add(j)
        scores.append((len(ui), c))
        if len(ui) > best[0]:
            best = (len(ui), c)
    # second best: the best rotation more than 20 deg away
    sec = max([s for s, c in scores if abs(wrap(c - best[1])) > math.radians(20)], default=0)
    return best[0], best[1], sec


rows = []
for seed in map(int, sys.argv[1:]):
    fr = frames(seed); sp = spins(fr)
    marks, info = [], []
    for a, b in sp:
        m = spin_marks(fr, a, b)
        off = float(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - fr[k][2][2])) for k in range(a, b + 1)])))
        pos = np.mean([fr[k][1][:2] for k in range(a, b + 1)], 0)
        marks.append(m); info.append((pos, off, a, b))
    print(f's{seed}: {len(sp)} spins, landmarks per spin {[len(m) for m in marks]}')
    for qi in range(len(sp)):
        for si in range(len(sp)):
            if si == qi:
                continue
            sc, psi, sec = match(marks[qi], marks[si])
            d = float(np.hypot(*(info[qi][0] - info[si][0])))
            perr = np.nan if psi is None else math.degrees(wrap(psi - (info[qi][1] - info[si][1])))
            rows.append((seed, qi, si, d, sc, len(marks[qi]), len(marks[si]), perr, sec))
    np.save(f'lm_marks_s{seed}.npy', np.array([[(m['b'], *m['L'], *m['R'], m['top'], m['bot'], m['n']) for m in ms] for ms in marks], dtype=object), allow_pickle=True)
    np.save(f'lm_info_s{seed}.npy', np.array([(p[0], p[1], o, a, b) for p, o, a, b in info]))
np.savez('lm_pairs.npz', P=np.array(rows, float))
P = np.array(rows, float)
print('pairs', len(P))
