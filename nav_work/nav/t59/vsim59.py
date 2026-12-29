"""t59/vsim59.py DOMAIN [DOMAIN ...] | --list : vision-sim held-out sequences -> the offline detector's twin input layout (input layer only,
no detector change). Frame source, sensor steps and truth come from t31/sim31.py (the T31a replay harness, design 055 section 66) unchanged.

Domains (T59 names): seq = seq039bTF (10), held = held039bTF (12), real = spd_realU (18), photo_old = photo_test s9000-9011 (12),
photo_gen = photo_test s9100-9111 (12). Tag = vs59<code>_<name> (code seq/hld/rea/pho/phg), every tag contains sNNN.
Per tag writes (t59/vsim/...):
  runs/TAG_frames/NNNNNN.jpg  portrait 360x640, JPEG Q92 like the twin recorder (evalset: recorded noisy frames; datagen: half-res clean
                              upsampled x2 + Gaussian pixel noise, sim31.frames exactly)
  runs/TAG.mover.txt          sim_t x y yaw (yaw 0: vision-sim movers never rotate; x y unused = 0)
  out/TAG.pose45.npz          sim_t; Rt/Ct = TRUE camera pose (cv axes, world-from-cam; evalset MuJoCo cam, datagen chained R_true/t_true);
                              Re/Ce = the SIM's OWN SENSOR MODEL chained from frame 0 (evalset gyro_rel/joint_step, datagen rel/step:
                              gyro + head-encoder rotation errors, odometry 10 % + 1 mm). Ce is pre-rotated by -0.1 deg/s x t about z
                              so ref46.Clip's twin yaw-drift correction cancels exactly. tspeed (target speed), still_s, dist (evalset
                              range_true, datagen NaN), npx (truth mover px), pok (all 1), valid, wt/we/vb/hull (hull 0 = unknown)
  seg/TAG.seg44.npz           truth mover masks (target + rival) in the seg44 format (evalset seg_type 5 & id; datagen t31/seg re-run masks)
  out/TAG.cases45.json        windows: i0 every 1 s with >= 2 s context on both sides (T in [2, T_end - 3] s), kind synT if the target is
                              visible+moving at i0 else synS, no points (the twin's fixation windows do not exist in sim)
  out/TAG.depth45.npz         empty (idx []) - no depth (only used for the 'false near < 0.6 m' count)
  K/TAG.json                  full-res intrinsics of the sequence (the runner sets ref46.KF / KH from it per chunk)
"""
import sys, os, json, glob
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59/vsim'
sys.path.insert(0, f'{N}/t31'); import sim31 as S31
DOM = dict(seq=('simrec/seq039bTF', 'seq'), held=('simrec/held039bTF', 'hld'), real=('simreal/spd_realU', 'rea'),
           photo_old=('photo/photo_test', 'pho'), photo_gen=('photo/photo_test', 'phg'))


def seqs(dom):
    pre, code = DOM[dom]; d = pre.split('/')[1]
    out = []
    for p in sorted((S31.DATA / d).glob('*.npz')):
        nm = p.stem
        if dom == 'photo_old' and not (nm.startswith('s90') and 9000 <= int(nm[1:]) <= 9011): continue
        if dom == 'photo_gen' and not (nm.startswith('s91') and 9100 <= int(nm[1:]) <= 9111): continue
        out.append((f'{pre}/{nm}', f'vs59{code}_{nm}'))
    return out


def chain(steps, R0, C0):
    """steps[i] = (rel, stp) with X_i = rel X_{i-1} + stp (camera axes); world-from-cam R_i = R_{i-1} rel^T, C_i = C_{i-1} - R_i stp"""
    n = len(steps); R = np.zeros((n, 3, 3)); C = np.zeros((n, 3)); R[0], C[0] = R0, C0
    for i in range(1, n):
        rel, stp = steps[i]; R[i] = R[i - 1] @ rel.T; C[i] = C[i - 1] - R[i] @ stp
        u, _, vt = np.linalg.svd(R[i]); R[i] = u @ vt
    return R, C


def turn(R, T):
    w = np.zeros(len(T))
    for i in range(1, len(T)):
        w[i] = np.degrees(np.arccos(np.clip((np.trace(R[i].T @ R[i - 1]) - 1) / 2, -1, 1))) / max(T[i] - T[i - 1], 1e-3)
    return w


def convert(seq, tag):
    if os.path.exists(f'{D}/out/{tag}.cases45.json'): print('skip', tag); return
    fd = f'{D}/runs/{tag}_frames'; os.makedirs(fd, exist_ok=True)
    E = list(S31.frames(seq, 'E')); Sx = list(S31.frames(seq, 'S'))
    n = len(E); T = np.array([f['sim_t'] for f in E]); T = T - T[0] + 0.0
    for f in E: cv2.imwrite(f'{fd}/{f["i"]:06d}.jpg', f['bgr'], [cv2.IMWRITE_JPEG_QUALITY, 92])
    open(f'{fd}/index.txt', 'w').write('\n'.join(f'{i:06d}.jpg {T[i]:.4f}' for i in range(n)) + '\n')
    evalset = S31._path(seq)[1] == 'evalset'
    if evalset:
        Rt = np.array([f['Rc'] for f in E]); Ct = np.array([f['C'] for f in E])
    else:
        Rt, Ct = chain([(f['rel'], f['stp']) for f in E], np.eye(3), np.zeros(3))
    Re, Ce = chain([(f['rel'], f['stp']) for f in Sx], Rt[0], Ct[0])
    a = -np.radians(0.1) * (T - T[0]); c, s_ = np.cos(a), np.sin(a)   # cancels ref46.Clip's +0.1 deg/s yaw rotation of C
    Ce = np.stack([c * Ce[:, 0] - s_ * Ce[:, 1], s_ * Ce[:, 0] + c * Ce[:, 1], Ce[:, 2]], 1)
    tr = S31.truth(seq); mv = tr['mv']; assert len(mv) == n, (len(mv), n)
    npx = mv.reshape(n, -1).sum(1).astype(np.int32); spd = tr['speed']; sts = tr['still_s']
    if evalset:
        rows = [json.loads(l) for l in open(str(S31._path(seq)[0])[:-4] + '.jsonl')]
        dist = np.array([r.get('range_true') if r.get('range_true') is not None else np.nan for r in rows], float)
    else: dist = np.full(n, np.nan)
    vb = np.r_[0.0, np.linalg.norm(np.diff(Ct, axis=0), axis=1) / np.maximum(np.diff(T), 1e-3)]
    valid = spd >= 0.05
    np.savez_compressed(f'{D}/out/{tag}.pose45.npz', sim_t=T, Rt=Rt, Ct=Ct, Re=Re, Ce=Ce, wt=turn(Rt, T), we=turn(Re, T), vb=vb, hull=np.zeros(n),
                        tspeed=spd, still_s=sts, dist=dist, npx=npx, valid=valid, pok=np.ones(n, bool))
    # seg44 format
    mb = np.full((n, 4), -1, np.int32); offs = np.zeros(n + 1, np.int64); parts = []; pos = 0
    for i in range(n):
        offs[i] = pos
        if npx[i]:
            ys, xs = np.nonzero(mv[i]); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max(); mb[i] = (x0, y0, x1, y1)
            b = np.packbits(mv[i][y0:y1 + 1, x0:x1 + 1].ravel()); parts.append(b); pos += len(b)
    offs[n] = pos
    np.savez_compressed(f'{D}/seg/{tag}.seg44.npz', sim_t=T, pok=np.ones(n, bool), off_ms=np.float64(0), npx=npx, mb=mb,
                        pb=np.full((n, 4), np.nan, np.float32), front=npx > 0, rend=np.ones(n, bool), off=offs,
                        bits=np.concatenate(parts) if parts else np.zeros(0, np.uint8))
    np.savetxt(f'{D}/runs/{tag}.mover.txt', np.c_[T, np.zeros(n), np.zeros(n), np.zeros(n)], fmt='%.4f')
    cases = []; t = 2.0
    while t + 1.0 <= T[-1] - 2.0 + 1e-6:
        i0 = int(np.searchsorted(T, t - 1e-6)); vm = bool(spd[i0] > 0.1 and npx[i0] >= 40)
        cases.append(dict(kind='synT' if vm else 'synS', i0=i0, t0=float(T[i0]), infix=False, lab='Tm' if vm else 'S', pts={}, rfull=vm)); t += 1.0
    np.savez_compressed(f'{D}/out/{tag}.depth45.npz', idx=np.zeros(0, np.int64), dep=np.zeros((0, 160, 90), np.float16))
    json.dump(dict(fx=float(S31.K(seq)[0, 0]), K=S31.K(seq).tolist(), fps=S31.fps_of(seq), seq=seq, evalset=evalset), open(f'{D}/K/{tag}.json', 'w'))
    json.dump(dict(tag=tag, cases=cases), open(f'{D}/out/{tag}.cases45.json', 'w'))
    rot = [np.degrees(np.arccos(np.clip((np.trace(Rt[i].T @ Re[i]) - 1) / 2, -1, 1))) for i in range(n)]
    print(tag, 'frames', n, 'T', round(T[-1], 2), 'windows', len(cases), 'moving-vis frames', int(((spd > 0.1) & (npx >= 40)).sum()),
          'sensor-vs-true rot err end/max deg', round(rot[-1], 2), round(max(rot), 2), flush=True)


if __name__ == '__main__':
    for d in ('runs', 'out', 'seg', 'K'): os.makedirs(f'{D}/{d}', exist_ok=True)
    if sys.argv[1] == '--list':
        for dom in DOM: print(dom, len(seqs(dom)), ' '.join(t for _, t in seqs(dom)))
        sys.exit()
    for dom in sys.argv[1:]:
        for seq, tag in seqs(dom): convert(seq, tag)
