"""panopair.py SEED...: every in-place turn -> panoramic snapshot (as snap2, rows TOP); every pair of snapshots: rotational
difference min over rotation (+-2 px vertical), heading error of the best rotation vs truth, truth distance."""
import sys, os, json, math, numpy as np, cv2
TOP = float(os.environ.get('TOP', '1')); DPP = 2.5
NAV = '/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav'
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
NC = int(round(45 / DPP)); NR0 = int(round(72 / DPP)); NP = int(round(360 / DPP)); NR = max(4, int(round(NR0 * TOP)))
colaz = (np.arange(NC) - (NC - 1) / 2) * DPP
out = []
for seed in map(int, sys.argv[1:]):
    CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
    R = [json.loads(l) for l in open(f'{NAV}/mc_s{seed}_L1.jsonl') if l.startswith('{"d_odom')]
    wall = np.array([r['wall'] for r in R]); fr = []
    for n, w in (l.split() for l in open(f'{CAM}/index.txt')):
        k = int(np.argmin(abs(wall - float(w))))
        if abs(wall[k] - float(w)) < 0.2: fr.append((n, R[k]['truth'], R[k]['odom'], float(w)))
    P = np.array([t for _, t, _, _ in fr]); turns = []; i = 0
    while i < len(fr):
        j = i; acc = 0
        while j + 1 < len(fr) and math.hypot(*(P[j + 1, :2] - P[i, :2])) < 0.3:
            acc += abs(wrap(P[j + 1, 2] - P[j, 2])); j += 1
        if acc >= 2 * math.pi * 0.9: turns.append((i, j)); i = j
        i += 1
    snaps = []
    for a, b in turns:
        S = np.zeros((NR, NP, 3)); C = np.zeros((NR, NP, 1))
        for k in range(a, b + 1):
            im = cv2.imread(f'{CAM}/{fr[k][0]}.jpg')
            lab = cv2.cvtColor(cv2.resize(im, (NC, NR0), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)[:NR]
            lab[..., 0] -= lab[..., 0].mean(); lab = lab[:, ::-1]
            ci = np.round(((np.degrees(fr[k][2][2]) + colaz) % 360) / DPP).astype(int) % NP
            np.add.at(S, (slice(None), ci), lab); np.add.at(C, (slice(None), ci), 1)
        off = np.degrees(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - fr[k][2][2])) for k in range(a, b + 1)])))
        snaps.append((S / np.maximum(C, 1), C[0, :, 0] > 0, off, P[a:b + 1, :2].mean(0)))
    IDX = (np.arange(NP)[:, None] + np.arange(NP)[None]) % NP
    for x in range(len(snaps)):
        for y in range(x + 1, len(snaps)):
            A, oa, offa, pa = snaps[x]; B, ob, offb, pb = snaps[y]
            best = (1e9, 0)
            for dv in range(-int(os.environ.get('DV','2')), int(os.environ.get('DV','2')) + 1):
                Av = A[max(0, dv):NR + min(0, dv)]; Bv = B[max(0, -dv):NR + min(0, -dv)]
                BR = Bv[:, IDX].transpose(1, 0, 2, 3); m = oa[None] & ob[IDX]
                d = np.abs(Av[None] - BR).sum(-1).mean(1)
                dd = (d * m).sum(1) / np.maximum(m.sum(1), 1) / 3
                dd[m.sum(1) < 0.7 * NP] = 1e9
                r = int(np.argmin(dd))
                if dd[r] < best[0]: best = (dd[r], r)
            # A(az) ~ B(az + r): heading of B's odom frame relative to A's = -r; truth offset check
            est = (-best[1] * DPP + offb - offa); true = 0.0  # both offs map odom->truth; rotation should equal offa-offb
            err = abs(np.degrees(wrap(math.radians(best[1] * DPP + offb - offa))))
            out.append((seed, x, y, best[0], err, float(np.hypot(*(pa - pb)))))
    if os.environ.get('DRAW'):
        import pickle; pickle.dump([(S, ok, off, p) for S, ok, off, p in snaps], open(f'snaps_s{seed}.pkl', 'wb'))
O = np.array(out)
for d0, d1 in ((0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 3), (3, 99)):
    m = (O[:, 5] >= d0) & (O[:, 5] < d1)
    if m.any(): print(f'dist {d0}-{d1} m: pairs {m.sum():3d}, diff min/median {O[m,3].min():.1f}/{np.median(O[m,3]):.1f}, heading err median {np.median(O[m,4]):.1f}')
np.save(f'panopair_T{TOP:g}.npy', O)
