"""snap.py SEED [DEG_PER_PX]: insect-style snapshot place recognition, offline on stored camera frames (stepG_cam/sSEED,
poses from nav/mc_sSEED_L1.jsonl). Memory: every near-full in-place turn (>= 0.9 turn within 0.3 m) -> one panoramic
snapshot: frames reduced to DEG_PER_PX (default 2.5 deg) Lab pixels, placed by azimuth = ODOMETRY heading + column angle,
averaged. Query: every other frame >= 20 s away from the snapshot's turn. Rotational image difference (RIDF): mean
|query - snapshot rotated| over the query's columns, min over rotation (1 px steps) and vertical shift +-2 px (camera
pitch varies); familiarity = min, heading = argmin. Writes OUT npz rows: query frame, snapshot id, min diff, est heading
(truth frame via the snapshot's odom->truth offset), truth dist / heading of query, query truth pose."""
import sys, json, math, numpy as np, cv2
import os; SELF = os.environ.get('SELF') == '1'
seed = int(sys.argv[1]); DPP = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
NAV = '/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav'
F = 180 / math.tan(math.radians(22.5))  # px, image 360 x 640 (portrait), horizontal fov 45 deg
R = [json.loads(l) for l in open(f'{NAV}/mc_s{seed}_L1.jsonl') if l.startswith('{"d_odom')]
wall = np.array([r['wall'] for r in R])
fr = []
for n, w in (l.split() for l in open(f'{CAM}/index.txt')):
    k = int(np.argmin(abs(wall - float(w))))
    if abs(wall[k] - float(w)) < 0.2:
        fr.append((n, R[k]['truth'], R[k]['odom'], float(w)))
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
# column azimuth (left = +), rows: elevation bins
NC = int(round(45 / DPP)); NR = int(round(72 / DPP)); NP = int(round(360 / DPP))
def low(n):
    im = cv2.imread(f'{CAM}/{n}.jpg')
    lab = cv2.cvtColor(cv2.resize(im, (NC, NR), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] -= lab[..., 0].mean()  # brightness offset out (lighting)
    return lab[:, ::-1]  # column 0 = rightmost (most clockwise), increasing azimuth to the left
colaz = (np.arange(NC) - (NC - 1) / 2) * DPP  # deg, + = left
L = {n: low(n) for n, _, _, _ in fr}
# turns
turns = []; i = 0; P = np.array([t for _, t, _, _ in fr])
while i < len(fr):
    j = i; acc = 0
    while j + 1 < len(fr) and math.hypot(*(P[j + 1, :2] - P[i, :2])) < 0.3:
        acc += abs(wrap(P[j + 1, 2] - P[j, 2])); j += 1
    if acc >= 2 * math.pi * 0.9:
        turns.append((i, j)); i = j
    i += 1
snaps = []
for a, b in turns:
    S = np.zeros((NR, NP, 3)); C = np.zeros((NR, NP, 1))
    for k in range(a, b + 1):
        n, t, o, _ = fr[k]
        az = (np.degrees(o[2]) + colaz) % 360; ci = np.round(az / DPP).astype(int) % NP
        np.add.at(S, (slice(None), ci), L[n]); np.add.at(C, (slice(None), ci), 1)
    ok = C[..., 0] > 0
    S = S / np.maximum(C, 1)
    off = np.degrees(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - fr[k][2][2])) for k in range(a, b + 1)])))
    pos = P[a:b + 1, :2].mean(0)
    snaps.append(dict(S=S, ok=ok, off=off, pos=pos, t0=fr[a][3], t1=fr[b][3], cover=ok[0].mean()))
print(f's{seed}: {len(fr)} frames, {len(snaps)} snapshots, cover ' + ' '.join(f'{s["cover"]:.2f}' for s in snaps))
IDX = (np.arange(NP)[:, None] + np.arange(NC)[None]) % NP  # rotation r -> snapshot columns
pre = []  # per snapshot, per vertical shift: rotated stacks
for s_ in snaps:
    d_ = {}
    for dv in (-2, -1, 0, 1, 2):
        Sv = s_['S'][max(0, -dv):NR + min(0, -dv)]; okv = s_['ok'][max(0, -dv):NR + min(0, -dv)]
        SR = Sv[:, IDX].transpose(1, 0, 2, 3)  # (NP, rows, NC, 3)
        MR = okv[:, IDX].transpose(1, 0, 2)    # (NP, rows, NC)
        d_[dv] = (SR, MR, MR.reshape(NP, -1).mean(1) >= 0.8, MR.reshape(NP, -1).sum(1) * 3)
    pre.append(d_)
rows = []
for qi, (n, t, o, w) in enumerate(fr):
    q = L[n]
    for si, s_ in enumerate(snaps):
        if SELF != (s_['t0'] - 0.1 <= w <= s_['t1'] + 0.1):
            continue
        best = (1e9, 0)
        for dv, (SR, MR, val, cnt) in pre[si].items():
            qv = q[max(0, dv):NR + min(0, dv)]
            d = (np.abs(qv[None] - SR).sum(-1) * MR).reshape(NP, -1).sum(1) / np.maximum(cnt, 1)
            d[~val] = 1e9
            r = int(np.argmin(d))
            if d[r] < best[0]:
                best = (float(d[r]), r)
        if best[0] >= 1e9:
            continue
        est = wrap(math.radians((best[1] + (NC - 1) / 2) * DPP + s_['off']))
        rows.append((qi, si, best[0], est, math.hypot(t[0] - s_['pos'][0], t[1] - s_['pos'][1]), t[2], t[0], t[1]))
np.savez(f'snap_s{seed}' + ('_self' if SELF else '') + '.npz', P=np.array(rows), pos=np.array([s['pos'] for s in snaps]))
print('rows', len(rows))
