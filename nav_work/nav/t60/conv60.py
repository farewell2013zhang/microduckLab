"""t60/conv60.py TAG RENDERDIR [--keep] : Blender renders (bk60.py) + plan (plan60.py) of one backyard sequence -> the offline detector's twin
input layout under t60/root (input layer only, like t59/vsim59.py; no detector change) + 3-class truth.
Writes
  root/t53/runs/TAG_frames/NNNNNN.jpg  360x640 portrait, + Gaussian pixel noise sd 3 (vision-sim PIXEL_NOISE), JPEG Q92 (twin recorder quality)
  truth/TAG/NNNNNN.png                 class map uint8: 0 static, 1 plant, 2 falling leaf, 3 plant / leaf shadow on static (sha < 0.88 shb),
                                       10 + k animal k   (neutral = 1, 2, 3; mover = >= 10)
  root/t53/seg/TAG.seg44.npz           mover truth (all animals) in the seg44 format
  root/diag45/out/TAG.pose45.npz       sim_t (twin frame times); Rt/Ct = twin TRUE camera pose, Re/Ce = twin SENSOR-MODEL pose (the twin's own
                                       frame; the yard render used Rt/Ct after one rigid move, relative motion identical); tspeed = 3-D speed of
                                       the most visible animal, still_s, dist (camera - animal), npx (truth px), valid, pok
  root/diag45/out/TAG.cases45.json     windows every 1 s, T in [2, T_end - 3] (as vsim59), synT if an animal is visible + moving at i0
  root/diag45/out/TAG.depth45.npz      empty (no depth)
  root/t34/runs/TAG.mover.txt          t x y yaw of the most visible animal (yaw: spin rule of the scorer)
Render PNGs are deleted after conversion unless --keep."""
import sys, os, json, glob, shutil
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = os.environ.get('T60D', f'{N}/t60'); R = f'{D}/root'   # T60D: smoke tests only
tag, RD = sys.argv[1], sys.argv[2]; KEEP = '--keep' in sys.argv
P = json.load(open(f'{D}/plan/{tag}.json')); Z = np.load(f'{D}/plan/{tag}.npz'); T = Z['T']; n = len(T); AN = Z['AN']
for d in ('t53/runs', 't53/seg', 'diag45/out', 't34/runs'): os.makedirs(f'{R}/{d}', exist_ok=True)
FD = f'{R}/t53/runs/{tag}_frames'; TD = f'{D}/truth/{tag}'; os.makedirs(FD, exist_ok=True); os.makedirs(TD, exist_ok=True)
rng = np.random.default_rng([P['seed'], 62])
missing = [i for i in range(n) if not os.path.exists(f'{RD}/rgb/{i:06d}.png') and not os.path.exists(f'{FD}/{i:06d}.jpg')]
assert not missing, f'missing renders {len(missing)} first {missing[:3]}'
npx = np.zeros(n, np.int32); apx = np.zeros((n, max(1, len(AN))), np.int32); masks = {}; neu = np.zeros(n, np.int32)
for i in range(n):
    fn = f'{i:06d}'
    if os.path.exists(f'{FD}/{fn}.jpg') and os.path.exists(f'{TD}/{fn}.png'):
        cl = cv2.imread(f'{TD}/{fn}.png', cv2.IMREAD_UNCHANGED)
    else:
        im = cv2.imread(f'{RD}/rgb/{fn}.png').astype(np.float32)
        im = np.clip(im + rng.normal(0, 3.0, im.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(f'{FD}/.{fn}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 92]); os.replace(f'{FD}/.{fn}.jpg', f'{FD}/{fn}.jpg')
        c = cv2.imread(f'{RD}/cls/{fn}.png')   # BGR
        b, g, r = c[..., 0] > 127, c[..., 1] > 127, c[..., 2] > 127
        cl = np.zeros(c.shape[:2], np.uint8); cl[g & ~r & ~b] = 1; cl[b & ~r & ~g] = 2
        for k, (kg, kb) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))): cl[r & (g == bool(kg)) & (b == bool(kb))] = 10 + k
        if os.path.exists(f'{RD}/sha/{fn}.png'):
            a = cv2.imread(f'{RD}/sha/{fn}.png', cv2.IMREAD_GRAYSCALE).astype(np.float32); bb = cv2.imread(f'{RD}/shb/{fn}.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
            sh = (a < 0.88 * bb) & (bb > 25) & (cl == 0); cl[sh] = 3
        cv2.imwrite(f'{TD}/.{fn}.png', cl); os.replace(f'{TD}/.{fn}.png', f'{TD}/{fn}.png')
    m = cl >= 10; npx[i] = int(m.sum()); neu[i] = int(((cl >= 1) & (cl <= 3)).sum())
    for k in range(len(AN)): apx[i, k] = int((cl == 10 + k).sum())
    if npx[i]: masks[i] = m
# animal kinematics
spd = np.zeros((max(1, len(AN)), n));
for k in range(len(AN)):
    p = AN[k][:, :3].astype(np.float64); v = np.zeros(n)
    v[1:-1] = np.linalg.norm(p[2:] - p[:-2], axis=1) / np.maximum(T[2:] - T[:-2], 1e-3); v[0], v[-1] = v[1], v[-2]
    v[AN[k][:, 9] < 0.5] = 0; spd[k] = v
main = np.argmax(apx, axis=1) if len(AN) else np.zeros(n, int)
tspeed = np.array([spd[main[i], i] if len(AN) else 0.0 for i in range(n)])
tspeed[npx == 0] = np.array([spd[:, i].max() if len(AN) else 0.0 for i in range(n)])[npx == 0]
still = np.zeros(n); last = -1e9
for i in range(n):
    if tspeed[i] > 0.1: last = T[i]
    still[i] = 0.0 if tspeed[i] > 0.1 else min(T[i] - last, 999.0)
C = Z['C']
dist = np.array([np.linalg.norm(AN[main[i]][i, :3] - C[i]) if len(AN) and npx[i] else np.nan for i in range(n)])


def turn(Rm):
    w = np.zeros(n)
    for i in range(1, n): w[i] = np.degrees(np.arccos(np.clip((np.trace(Rm[i].T @ Rm[i - 1]) - 1) / 2, -1, 1))) / max(T[i] - T[i - 1], 1e-3)
    return w


Ct = Z['Ct']; vb = np.r_[0.0, np.linalg.norm(np.diff(Ct, axis=0), axis=1) / np.maximum(np.diff(T), 1e-3)]
np.savez_compressed(f'{R}/diag45/out/{tag}.pose45.npz', sim_t=T, Rt=Z['Rt'], Ct=Ct, Re=Z['Re'], Ce=Z['Ce'], wt=turn(Z['Rt']), we=turn(Z['Re']), vb=vb, hull=np.zeros(n),
                    tspeed=tspeed, still_s=still, dist=dist, npx=npx, valid=tspeed >= 0.05, pok=np.ones(n, bool))
mb = np.full((n, 4), -1, np.int32); offs = np.zeros(n + 1, np.int64); parts = []; pos = 0
for i in range(n):
    offs[i] = pos
    if i in masks:
        ys, xs = np.nonzero(masks[i]); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max(); mb[i] = (x0, y0, x1, y1)
        bt = np.packbits(masks[i][y0:y1 + 1, x0:x1 + 1].ravel()); parts.append(bt); pos += len(bt)
offs[n] = pos
np.savez_compressed(f'{R}/t53/seg/{tag}.seg44.npz', sim_t=T, pok=np.ones(n, bool), off_ms=np.float64(0), npx=npx, mb=mb, pb=np.full((n, 4), np.nan, np.float32),
                    front=npx > 0, rend=np.ones(n, bool), off=offs, bits=np.concatenate(parts) if parts else np.zeros(0, np.uint8))
mx = np.array([AN[main[i]][i, 0] if len(AN) else 0 for i in range(n)]); my = np.array([AN[main[i]][i, 1] if len(AN) else 0 for i in range(n)])
myaw = np.array([AN[main[i]][i, 3] if len(AN) else 0 for i in range(n)])
np.savetxt(f'{R}/t34/runs/{tag}.mover.txt', np.c_[T, mx, my, myaw], fmt='%.4f')
open(f'{FD}/index.txt', 'w').write('\n'.join(f'{i:06d}.jpg {T[i]:.4f}' for i in range(n)) + '\n')
cases = []; t = 2.0
while t + 1.0 <= T[-1] - 2.0 + 1e-6:
    i0 = int(np.searchsorted(T, t - 1e-6)); vm = bool(tspeed[i0] > 0.1 and npx[i0] >= 40)
    cases.append(dict(kind='synT' if vm else 'synS', i0=i0, t0=float(T[i0]), infix=False, lab='Tm' if vm else 'S', pts={}, rfull=vm)); t += 1.0
np.savez_compressed(f'{R}/diag45/out/{tag}.depth45.npz', idx=np.zeros(0, np.int64), dep=np.zeros((0, 160, 90), np.float16))
json.dump(dict(tag=tag, cases=cases), open(f'{R}/diag45/out/{tag}.cases45.json', 'w'))
np.savez_compressed(f'{D}/truth/{tag}.stats.npz', npx=npx, apx=apx, neu=neu, tspeed=tspeed, main=main, spd=spd)
vm = (tspeed > 0.1) & (npx >= 40)
print(tag, 'frames', n, 'windows', len(cases), 'animal-visible frames', int((npx >= 40).sum()), 'visible-moving', int(vm.sum()),
      'neutral px mean %', round(100 * neu.mean() / (640 * 360), 1), flush=True)
if not KEEP: shutil.rmtree(RD, ignore_errors=True)
