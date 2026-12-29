"""t7f/epi_eval2.py SET [MODE]: (from t7e/epi_eval.py) T7f: + the long baseline (epi2.long_pair over the sensors' steps) and the
robust global gain; saves z0 (t7e: ratio gain, 1 frame), z1/c1 (robust gain, 1 frame), zk/ck (robust gain, long), k.
Original doc: epi_evidence vs net Bb's p(moving) on the same frames, pixel separability.
SET: held | photo_old | t7r_l_s8 | t7t_l_s9.  MODE: sensor (default: the camera step as the robot has it) | truth (ablation:
true camera step; photo_old R_true/t_true, twin simulator pose; held has no truth step stored in the same axes -> n/a).
Per frame at the net size (90x160): labels 0 background, 1 mover boundary (mover px with a non-mover 4-neighbour),
2 mover interior textured (epi confidence > 2), 3 mover interior plain, -1 ignore (mixed px: area share in (0, 0.5],
a 1-px ring outside the mover; twin: between the box's colour mask and its bbox + 40 px at full size, as twin_eval).
Camera class from the sensor step: walk |t| > 4 mm; turn (else) rotation > 0.3 deg; quiet otherwise.
Saves t7e/res/SET_MODE.npz: per kept pixel (all mover px, 10 % of background px) epi z, conf, Bb p, label, class, frame;
plus timing and per-frame meta."""
import sys, os, time, json
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7n'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import motion_net as MN, datagen as DG
import epi2 as E2
from epi2 import epi_evidence, long_pair
torch.set_num_threads(1)
VS = Path('/Users/samsung-pc/MicroduckLab/vision-sim')
OUT = os.environ.get('EPI_OUT', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/res'); os.makedirs(OUT, exist_ok=True)
W, H = 90, 160


class Bb:
    def __init__(self):
        ck = torch.load(VS / 'models/motion_net/Bb/last.pt', map_location='cpu', weights_only=False)
        m = ck['meta']; self.net = MN.MotionNet(m['width'], boundary=m.get('boundary', False)); self.net.load_state_dict(ck['state']); self.net.eval()
        self.cw = np.array(m['class_weights'])

    def __call__(self, now, prev, R, t, n, d, K):
        pc, valid = MN.carried(prev, R, t, n, d, K)
        with torch.no_grad(): o = self.net(MN.inputs(now, pc, valid))
        p = torch.softmax(o[0], 1)[0].numpy() / self.cw[:, None, None]; p = p / p.sum(0, keepdims=True)
        return p[1], p.argmax(0) == 1


def labels_from_frac(frac, ignore_extra=None):
    mv = frac > 0.5
    lab = np.zeros(frac.shape, np.int8)
    ring = cv2.dilate(mv.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    lab[ring & ~mv] = -1; lab[(frac > 0) & ~mv] = -1
    if ignore_extra is not None: lab[ignore_extra & ~mv] = -1
    inner = cv2.erode(mv.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0
    lab[mv & ~inner] = 1; lab[mv & inner] = 3
    return lab


def cam_class(R, t):
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return 0 if np.linalg.norm(t) > 0.004 else (1 if ang > 0.3 else 2)   # 0 walk, 1 turn, 2 quiet


def gen_held(mode):
    for p in sorted((VS / 'data/held039bTF').glob('*.npz')):
        zf = np.load(p)
        z = {k: zf[k] for k in ('K', 'target_geom', 'noisy', 'clean', 'no_target', 'seg_id', 'seg_type', 'gyro_rel', 'joint_step', 'sensor_normal', 'sensor_height')}
        K = z['K'].copy(); K[:2] *= W / z['noisy'].shape[2]; tg = int(z['target_geom'])
        movers = [tg, tg - 1] if 'rival' in p.stem else [tg]
        for f in range(1, len(z['noisy'])):
            moving = (z['seg_type'][f] == 5) & np.isin(z['seg_id'][f], movers)
            if moving.sum() < 20 * 16: continue
            now = cv2.resize(z['noisy'][f], (W, H), interpolation=cv2.INTER_AREA); prev = cv2.resize(z['noisy'][f - 1], (W, H), interpolation=cv2.INTER_AREA)
            frac = cv2.resize(moving.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
            diff = np.abs(z['clean'][f].astype(np.int16) - z['no_target'][f].astype(np.int16)).max(-1) > DG.LIGHT_DIFF
            light = cv2.resize((diff & ~moving).astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0
            k, Rk, tk = long_pair([(z['gyro_rel'][j], z['joint_step'][j]) for j in range(f, 0, -1)])
            past = cv2.resize(z['noisy'][f - k], (W, H), interpolation=cv2.INTER_AREA)
            m = max(k // 2, 1); Rm, tm = E2.compose([(z['gyro_rel'][j], z['joint_step'][j]) for j in range(f - m + 1, f + 1)])
            mid = (cv2.resize(z['noisy'][f - m], (W, H), interpolation=cv2.INTER_AREA), Rm, tm, z['sensor_normal'][f - m], float(z['sensor_height'][f - m]), m)
            lp = (past, Rk, tk, z['sensor_normal'][f - k], float(z['sensor_height'][f - k]), k, mid)
            yield f'{p.stem}/{f}', now, prev, z['gyro_rel'][f], z['joint_step'][f], z['sensor_normal'][f - 1], float(z['sensor_height'][f - 1]), K, frac, None, light, lp


def gen_photo(mode):
    paths = [p for p in sorted((VS / 'data/photo_test').glob('s*.npz')) if 9000 <= int(p.stem[1:]) < 9100]
    for p in paths:
        z = np.load(p); rgb, lab = z['rgb'], z['label']
        K = z['K_half'].copy(); K[:2] *= W / rgb.shape[2]
        rng = np.random.default_rng(int(p.stem[1:]))
        for f in range(4, len(rgb), 5):   # every 5th frame
            mv = (lab[f] & 7) == 1
            if mv.sum() < 20 * 4: continue
            gain = rng.uniform(0.8, 1.2)
            def noisy(im, gg):
                a = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) * gg + rng.normal(0, 1.5, (H, W, 3))
                return np.clip(a, 0, 255).astype(np.uint8)
            now = noisy(rgb[f], gain); prev = noisy(rgb[f - 1], gain * rng.uniform(0.97, 1.03))
            frac = cv2.resize(mv.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
            light = cv2.resize((((lab[f] >> 3) & 1) == 1).astype(np.uint8), (W, H), interpolation=cv2.INTER_AREA) > 0
            R, t = (z['R_true'][f], z['t_true'][f]) if mode == 'truth' else (z['rel'][f], z['step'][f])
            RR, TT = ('R_true', 't_true') if mode == 'truth' else ('rel', 'step')
            k, Rk, tk = long_pair([(z[RR][j], z[TT][j]) for j in range(f, 0, -1)])
            r2 = np.random.default_rng([int(p.stem[1:]), f])
            pa = cv2.resize(rgb[f - k], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) * gain * r2.uniform(0.97, 1.03) + r2.normal(0, 1.5, (H, W, 3))
            m = max(k // 2, 1); Rm, tm = E2.compose([(z[RR][j], z[TT][j]) for j in range(f - m + 1, f + 1)])
            pm = prev if m == 1 else np.clip(cv2.resize(rgb[f - m], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) * gain * r2.uniform(0.97, 1.03) + r2.normal(0, 1.5, (H, W, 3)), 0, 255).astype(np.uint8)
            mid = (pm, Rm, tm, z['normal'][f - m], float(z['height'][f - m]), m)
            lp = (np.clip(pa, 0, 255).astype(np.uint8), Rk, tk, z['normal'][f - k], float(z['height'][f - k]), k, mid)
            yield f'{p.stem}/{f}', now, prev, R, t, z['normal'][f - 1], float(z['height'][f - 1]), K, frac, None, light, lp


def gen_twin(tag, mode):
    import twin_eval as TE
    from load import load, robotd_at, RUNS
    from cam import cam_pose, F as FPX, CX, CY
    from truth import box_mask
    F, Z, pose_truth, mv, still = TE.setup(tag)
    D = load(tag); sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
    S = robotd_at(D['R'], F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
    P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
    def pose_robotd(i):
        hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
        C, Rwc = cam_pose(hd, *S['odom'][i], now=True); return Rwc @ P, C
    pose = pose_truth if mode == 'truth' else pose_robotd
    K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]]); K[:2] *= W / 360
    for kind, idx in (('mv', mv), ('still', still)):
        for i in idx:
            R1, C1 = pose(i); R0, C0 = pose(i - 1)
            rel, stp, nrm, hgt = R1.T @ R0, R1.T @ (C0 - C1), R0.T @ np.array([0, 0, -1.0]), float(C0[2])
            bgr = cv2.imread(F['path'][i]); a = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            b = cv2.cvtColor(cv2.imread(F['path'][i - 1]), cv2.COLOR_BGR2RGB)
            y0, y1, x0, x1 = int(Z['y0'][i]), int(Z['y1'][i]), int(Z['x0'][i]), int(Z['x1'][i])
            pm = np.zeros(bgr.shape[:2], bool); pm[max(0, y0 - 20):max(0, y1 + 21), max(0, x0 - 20):max(0, x1 + 21)] = True
            bm = box_mask(bgr) & pm
            excl = np.zeros(bgr.shape[:2], bool); excl[max(0, y0 - 40):max(0, y1 + 41), max(0, x0 - 40):max(0, x1 + 41)] = True
            frac = cv2.resize(bm.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
            ign = cv2.resize(excl.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0
            now = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA); prev = cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA)
            steps = []
            for j in range(i, max(i - E2.LONG_CAP, 0), -1):
                if F['sim_t'][j] - F['sim_t'][j - 1] > 0.1: break
                Ra, Ca = pose(j); Rb, Cb = pose(j - 1); steps.append((Ra.T @ Rb, Ra.T @ (Cb - Ca)))
            k, Rk, tk = long_pair(steps)
            Rp, Cp = pose(i - k)
            pa = cv2.resize(cv2.cvtColor(cv2.imread(F['path'][i - k]), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
            m = max(k // 2, 1); Rq, Cq = pose(i - m); Ri, Ci = pose(i)
            pm = cv2.resize(cv2.cvtColor(cv2.imread(F['path'][i - m]), cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA)
            mid = (pm, Ri.T @ Rq, Ri.T @ (Cq - Ci), Rq.T @ np.array([0, 0, -1.0]), float(Cq[2]), m)
            lp = (pa, Rk, tk, Rp.T @ np.array([0, 0, -1.0]), float(Cp[2]), k, mid)
            yield f'{kind}/{i}', now, prev, rel, stp, nrm, hgt, K, frac, ign, None, lp


if __name__ == '__main__':
    set_name = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else 'sensor'
    gen = {'held': gen_held, 'photo_old': gen_photo}.get(set_name)
    it = gen(mode) if gen else gen_twin(set_name, mode)
    bb = Bb(); rng = np.random.default_rng(0)
    cols = {k: [] for k in ('z0', 'z', 'c', 'zk', 'ck', 'zm', 'p', 'lab', 'cls', 'fr', 'kk')}
    meta, tim, timk = [], [], []
    save_frames = {}
    for k, (name, now, prev, R, t, n, d, K, frac, ign, light, lp) in enumerate(it):
        lab = labels_from_frac(frac, ign)
        if light is not None: lab[light & (lab == 0)] = -2   # the movers' own light (shadows, reflections): kept apart
        if (lab > 0).sum() < 20: continue
        E2.GAIN_MODE[0] = 'ratio'; z0, _c0 = epi_evidence(now, prev, R, t, K, n, d); E2.GAIN_MODE[0] = 'robust'
        t0 = time.perf_counter(); z, c = epi_evidence(now, prev, R, t, K, n, d); t1 = time.perf_counter()
        past, Rk, tk, nk, hk, kk, mid = lp
        if kk >= 2: zk, ck = epi_evidence(now, past, Rk, tk, K, nk, hk, levels=3)
        else: zk, ck = z, c
        if mid[5] >= 2: zm, _cm = epi_evidence(now, mid[0], mid[1], mid[2], K, mid[3], mid[4], levels=3)
        else: zm = z
        tim.append(time.perf_counter() - t0); timk.append(time.perf_counter() - t1)
        p, dec = bb(now, prev, R, t, n, d, K)
        lab[(lab == 3) & (c > 2)] = 2
        cl = cam_class(R, t)
        keep = (lab > 0) | (lab == -2) | ((lab == 0) & (rng.random(lab.shape) < 0.1))
        fi = len(meta)
        for key, arr in (('z0', z0), ('z', z), ('c', c), ('zk', zk), ('ck', ck), ('zm', zm), ('p', p)): cols[key].append(arr[keep].astype(np.float16 if key != 'p' else np.float32))
        cols['kk'].append(np.full(keep.sum(), kk, np.int8))
        cols['lab'].append(lab[keep]); cols['cls'].append(np.full(keep.sum(), cl, np.int8)); cols['fr'].append(np.full(keep.sum(), fi, np.int32))
        mvm = lab > 0
        meta.append(dict(name=name, cls=cl, npx=int(mvm.sum()), bb_rec=float(dec[mvm].mean()), bb_fp=float(dec[lab == 0].mean()),
                         epi_b_cov=float((c[lab == 1] > 2).mean()) if (lab == 1).any() else 0.0, tn=float(np.linalg.norm(t)), k=int(kk), tk=float(np.linalg.norm(tk))))
        save_frames[name] = None
        if k % 200 == 0: print(set_name, mode, k, name, f'{1000 * np.median(tim):.1f} ms', flush=True)
    np.savez_compressed(f'{OUT}/{set_name}_{mode}.npz', **{k: np.concatenate(v) for k, v in cols.items()})
    json.dump(dict(meta=meta, epi_ms_p50=1000 * float(np.median(tim)), epi_ms_p95=1000 * float(np.percentile(tim, 95)), long_ms_p50=1000 * float(np.median(timk))),
              open(f'{OUT}/{set_name}_{mode}.json', 'w'))
    print('done', set_name, mode, len(meta), f'epi {1000 * np.median(tim):.2f} ms p50', flush=True)
