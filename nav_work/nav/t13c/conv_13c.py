"""t13b/conv_train.py TAG [MAXCLIPS]: T13b - a twin TRAINING recording (seeds 1001+) -> datagen-format clips for train_t13b.py.
Clips of L consecutive frames (one camera period apart), windows every 8 frames (overlapping), picked by the clip's middle frame:
moving box visible (>= 40 px, >= 0.05 m/s) all up to 60 %, box still visible (< 0.02 m/s) up to 20 %, box not visible up to 20 %
(hard negatives: walking, head turns, shadows, legs, floor). Labels at half size (180 x 320), classes as the net's
(motion_net: 1 moving solid, 3 still thing) plus 6 = 'static, kind unknown' (everything that is not the box: the twin has no
other movers; the trainer scores it as not-moving) and 7 = ignore (the 3 px rim of the box truth, cannot-tell frames' box
area, box pixels at 0.02-0.05 m/s). Light bit 0 (the trainer ignores light on 6/7). Camera step: true pose + sensor-like noise
(rotation 0.15 deg, translation 2 mm + 5 %). Out: vision-sim/data/twin_t13c/TAG_cNNN.npz (+ index line in index.txt)."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c')
import twinio13c as T
OUT = os.environ.get('CONV_OUT', '/Users/samsung-pc/MicroduckLab/vision-sim/data/twin_t13c'); os.makedirs(OUT, exist_ok=True)
L = 24
STRIDE = 8   # windows overlap by 2/3: more moving clips from short visible spells
tag = sys.argv[1]; maxc = int(sys.argv[2]) if len(sys.argv) > 2 else 100
F, Z, pose, ok = T.setup(tag)
n = len(F['sim_t']); rng = np.random.default_rng(abs(hash(tag)) % (1 << 31))
vis = Z['npx_v'] >= 40; sp = Z['speed']
cand = {'mov': [], 'still': [], 'none': []}
i = 1
while i + L <= n:
    if ok[i + 1:i + L].all():
        m = i + L // 2
        k = 'mov' if vis[m] and sp[m] >= 0.05 else 'still' if vis[m] and sp[m] < 0.02 else 'none' if Z['npx'][m] < 10 else None
        if k: cand[k].append(i)
        i += STRIDE
    else:
        i += 1
quota = {'mov': int(0.6 * maxc), 'still': int(0.2 * maxc), 'none': int(0.15 * maxc)}
pick = []
for k, v in cand.items():
    v = list(rng.permutation(v))[:quota[k]]; pick += [(k, s) for s in v]
down = np.array([0, 0, -1.0])
def noisy(Rr, t):
    w = rng.normal(0, np.radians(0.15), 3); return cv2.Rodrigues(w)[0] @ Rr, t + rng.normal(0, 0.002, 3) + rng.normal(0, 0.05) * t
rows = []
for ci, (kind, s) in enumerate(sorted(pick, key=lambda x: x[1])):
    rgb, lab, rel, stp, nrm, hgt = [], [], [], [], [], []
    namb = 0
    for f in range(s, s + L):
        bgr = cv2.imread(F['path'][f])
        tm, amb = T.truth(bgr, Z, f)
        c = np.full(bgr.shape[:2], 6, np.uint8)
        if tm.any():
            rim = cv2.dilate(tm.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~cv2.erode(tm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            v = 1 if sp[f] >= 0.05 else 3 if sp[f] < 0.02 else 7
            c[tm] = v; c[rim] = 7
            if amb:
                namb += 1
                Hs = T.TT._outline(bgr.shape[:2], Z['uv'][f], int(Z['sx'][f]), int(Z['sy'][f])).astype(np.uint8)
                c[cv2.dilate(Hs, np.ones((31, 31), np.uint8)).astype(bool)] = 7
        # half size: ignore wins, then moving, then majority (as datagen._half_label lets small movers survive)
        b = c.reshape(320, 2, 180, 2).transpose(0, 2, 1, 3).reshape(320, 180, 4)
        h = np.where((b == 7).any(-1), 7, np.where((b == 1).sum(-1) >= 2, 1, np.where((b == 3).sum(-1) >= 2, 3, 6))).astype(np.uint8)
        rgb.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (180, 320), interpolation=cv2.INTER_AREA)); lab.append(h)
        if f == s:
            rel.append(np.eye(3)); stp.append(np.zeros(3))
        else:
            r_, t_, _, _ = T.cam_step(pose, f, f - 1); r_, t_ = noisy(r_, t_); rel.append(r_); stp.append(t_)
        Rf, Cf = pose(f); nrm.append(Rf.T @ down); hgt.append(float(Cf[2]) + rng.normal(0, 0.005))
    K_half = T.K_FULL.copy(); K_half[:2] *= 0.5
    name = f'{tag}_c{ci:03d}'
    np.savez_compressed(f'{OUT}/{name}.npz', rgb=np.stack(rgb), label=np.stack(lab), rel=np.stack(rel), step=np.stack(stp),
                        normal=np.stack(nrm), height=np.array(hgt), K_half=K_half, info=np.array(json.dumps(dict(tag=tag, start=int(s), kind=kind))))
    rows.append(f'{name} {kind} {s} amb={namb} mov_px={int(sum((l == 1).sum() for l in lab))}')
open(f'{OUT}/index.txt', 'a').write('\n'.join(rows) + '\n')
print(tag, 'candidates', {k: len(v) for k, v in cand.items()}, 'clips', {k: sum(1 for p in pick if p[0] == k) for k in cand}, 'frames', len(pick) * L)
