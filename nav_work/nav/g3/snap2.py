"""snap2.py SEED: as snap.py, but the query is a partial panorama of the frames in the last W s (env W, 0 = one frame;
ant-like scanning: the robot's own turning widens the view), stitched by ODOMETRY heading, and only the top TOP fraction
of the image rows (env TOP, 1 = all; insects weigh the upper field / skyline: far things change less with position).
Match = min over rotation and vertical shift (+-2 px) of mean |query - snapshot| over bins valid in both, the overlap
>= 80 % of the query's valid bins. Output snap2_sSEED_W{W}_T{TOP}.npz (rows as snap.py + query azimuth span)."""
import sys, os, json, math, numpy as np, cv2
seed = int(sys.argv[1]); DPP = 2.5
W = float(os.environ.get('W', '0')); TOP = float(os.environ.get('TOP', '1'))
CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
NAV = '/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav'
R = [json.loads(l) for l in open(f'{NAV}/mc_s{seed}_L1.jsonl') if l.startswith('{"d_odom')]
wall = np.array([r['wall'] for r in R])
fr = []
for n, w in (l.split() for l in open(f'{CAM}/index.txt')):
    k = int(np.argmin(abs(wall - float(w))))
    if abs(wall[k] - float(w)) < 0.2:
        fr.append((n, R[k]['truth'], R[k]['odom'], float(w)))
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
NC = int(round(45 / DPP)); NR0 = int(round(72 / DPP)); NP = int(round(360 / DPP)); NR = max(4, int(round(NR0 * TOP)))
def low(n):
    im = cv2.imread(f'{CAM}/{n}.jpg')
    lab = cv2.cvtColor(cv2.resize(im, (NC, NR0), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)[:NR]
    lab[..., 0] -= lab[..., 0].mean()
    return lab[:, ::-1]
colaz = (np.arange(NC) - (NC - 1) / 2) * DPP
L = {n: low(n) for n, _, _, _ in fr}
def build(ks, h0=0.0):
    S = np.zeros((NR, NP, 3)); C = np.zeros((NR, NP, 1))
    for k in ks:
        n, t, o, _ = fr[k]
        ci = np.round(((np.degrees(o[2] - h0) + colaz) % 360) / DPP).astype(int) % NP
        np.add.at(S, (slice(None), ci), L[n]); np.add.at(C, (slice(None), ci), 1)
    return S / np.maximum(C, 1), C[0, :, 0] > 0
P = np.array([t for _, t, _, _ in fr]); T_ = np.array([w for *_, w in fr])
turns = []; i = 0
while i < len(fr):
    j = i; acc = 0
    while j + 1 < len(fr) and math.hypot(*(P[j + 1, :2] - P[i, :2])) < 0.3:
        acc += abs(wrap(P[j + 1, 2] - P[j, 2])); j += 1
    if acc >= 2 * math.pi * 0.9:
        turns.append((i, j)); i = j
    i += 1
snaps = []
for a, b in turns:
    S, ok = build(range(a, b + 1))
    off = np.degrees(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - fr[k][2][2])) for k in range(a, b + 1)])))
    snaps.append(dict(S=S, ok=ok, off=off, pos=P[a:b + 1, :2].mean(0), t0=fr[a][3], t1=fr[b][3]))
IDX = (np.arange(NP)[:, None] + np.arange(NP)[None]) % NP
pre = []
for s_ in snaps:
    d_ = {}
    for dv in (-2, -1, 0, 1, 2):
        Sv = s_['S'][max(0, -dv):NR + min(0, -dv)]
        d_[dv] = (Sv[:, IDX].transpose(1, 0, 2, 3), s_['ok'][IDX])  # (NP rot, rows, NP, 3), (NP rot, NP)
    pre.append(d_)
rows = []
for qi in range(len(fr)):
    n, t, o, w = fr[qi]
    ks = [k for k in range(qi, -1, -1) if T_[qi] - T_[k] <= W + 1e-6]
    Q, qok = build(ks, h0=o[2])  # query panorama with the query's own heading at azimuth 0
    qc = np.where(qok)[0]; span = len(qc) * DPP
    for si, s_ in enumerate(snaps):
        if s_['t0'] - 20 <= T_[ks[-1]] and T_[qi] <= s_['t1'] + 20:
            continue
        best = (1e9, 0)
        for dv, (SR, MR) in pre[si].items():
            qv = Q[max(0, dv):NR + min(0, dv)][:, qc]  # (rows, nq, 3)
            m = MR[:, qc]  # (rot, nq)
            d = np.abs(qv[None] - SR[:, :, qc]).sum(-1).mean(1)  # (rot, nq)
            num = (d * m).sum(1); cnt = m.sum(1)
            dd = np.where(cnt >= 0.8 * len(qc), num / np.maximum(cnt, 1) / 3, 1e9)
            r = int(np.argmin(dd))
            if dd[r] < best[0]:
                best = (float(dd[r]), r)
        if best[0] >= 1e9:
            continue
        est = wrap(math.radians(best[1] * DPP + s_['off']))
        rows.append((qi, si, best[0], est, math.hypot(t[0] - s_['pos'][0], t[1] - s_['pos'][1]), t[2], t[0], t[1], span))
np.savez(f'snap2_s{seed}_W{W:g}_T{TOP:g}.npz', P=np.array(rows), pos=np.array([s['pos'] for s in snaps]))
print(f's{seed} W {W} TOP {TOP}: {len(snaps)} snapshots, rows {len(rows)}')
