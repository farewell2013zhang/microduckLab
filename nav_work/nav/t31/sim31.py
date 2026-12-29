"""t31/sim31.py: design 055 T31a - vision-sim sequences as a tracker frame source + truth (no twin code).
Sequence id = 'DOMAIN/NAME' (e.g. simrec/held039bTF/camo_wood_s303, photo/s9000). seqs(domain) lists them.
frames(seq, setting) yields dicts like t7q/common.frames: i, sim_t, bgr (640 tall x 360 wide), Rc, C (exact pose if known else None),
rel, stp (X_new = rel X_old + stp, cv2 camera axes), gap, normal (floor normal in the camera, down), height.
setting 'E' = exact sim step, 'S' = the sim's sensor model step (rotation gyro+encoders, odometry/tilt/height errors).
K(seq) = the sequence's full-res intrinsics. truth(seq) -> dict of per-frame arrays for sc31.py (see there)."""
import os, sys, json, glob
from pathlib import Path
import numpy as np, cv2
VS = Path('/Users/samsung-pc/MicroduckLab/vision-sim'); DATA = VS / 'data'
SX = np.diag([1.0, -1.0, -1.0])
DOMAINS = {
    'simrec': [('evalset', 'seq039bTF'), ('evalset', 'held039bTF')],
    'simreal': [('evalset', 'spd_realU')],
    'photo': [('datagen', 'photo_test')],
    'style': [('datagen', 'datagen_t7t')],
    't13c': [('datagen', 'datagen_t13c')],
}
PIXEL_NOISE = None


def seqs(domain):
    out = []
    for kind, d in DOMAINS[domain]:
        for p in sorted((DATA / d).glob('*.npz')):
            out.append(f'{domain}/{d}/{p.stem}')
    return out


def _path(seq):
    dom, d, name = seq.split('/')
    return DATA / d / f'{name}.npz', ('evalset' if d in ('seq039bTF', 'held039bTF', 'spd_realU') else 'datagen')


def K(seq):
    p, kind = _path(seq); z = np.load(p)
    return np.array(z['K'] if kind == 'evalset' else z['K_full'], float)


def _noise():
    global PIXEL_NOISE
    if PIXEL_NOISE is None:
        sys.path.insert(0, str(VS)); import track_sim as T; PIXEL_NOISE = float(T.PIXEL_NOISE)
    return PIXEL_NOISE


def _info(z):
    import ast
    return ast.literal_eval(str(z['info']))


def fps_of(seq):
    p, kind = _path(seq)
    if kind == 'evalset': return 15.0
    return float(_info(np.load(p)).get('fps', 15.0))


def frames(seq, setting='E', f0=0, f1=None):
    p, kind = _path(seq); z = np.load(p)
    if kind == 'evalset':
        noisy = z['noisy']; n = len(noisy); M, P = z['cam_mat'], z['cam_pos']
        t = [json.loads(l)['t'] for l in open(str(p)[:-4] + '.jsonl')]
        for i in range(f0, n if f1 is None else min(f1, n)):
            Rc = M[i] @ SX; C = P[i]; gap = i == 0
            if setting == 'E':
                if gap: rel, stp = np.eye(3), np.zeros(3)
                else: rel = Rc.T @ (M[i - 1] @ SX); stp = Rc.T @ (P[i - 1] - C)
                normal = Rc.T @ np.array([0, 0, -1.0]); height = float(C[2])
            else:
                rel, stp = (np.eye(3), np.zeros(3)) if gap else (np.asarray(z['gyro_rel'][i], float), np.asarray(z['joint_step'][i], float))
                normal = np.asarray(z['sensor_normal'][i], float); height = float(z['sensor_height'][i])
            yield dict(i=i, sim_t=float(t[i]), bgr=cv2.cvtColor(noisy[i], cv2.COLOR_RGB2BGR), Rc=Rc, C=C, rel=rel, stp=stp, gap=gap, normal=normal, height=height)
    else:
        rgb = z['rgb']; n = len(rgb); fps = float(_info(z).get('fps', 15.0)); sd = _noise()
        rng = np.random.default_rng([int(Path(p).stem[1:]), 31])
        for i in range(n if f1 is None else min(f1, n)):
            full = cv2.resize(rgb[i], (360, 640), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            full = np.clip(full + rng.normal(0, sd, full.shape), 0, 255).astype(np.uint8)
            if i < f0: continue
            gap = i == 0
            if gap: rel, stp = np.eye(3), np.zeros(3)
            elif setting == 'E': rel, stp = np.asarray(z['R_true'][i], float), np.asarray(z['t_true'][i], float)
            else: rel, stp = np.asarray(z['rel'][i], float), np.asarray(z['step'][i], float)
            yield dict(i=i, sim_t=i / fps, bgr=cv2.cvtColor(full, cv2.COLOR_RGB2BGR), Rc=np.eye(3), C=np.zeros(3), rel=rel, stp=stp, gap=gap,
                       normal=np.asarray(z['normal'][i], float), height=float(z['height'][i]))


def _dg_paths(seed):
    """datagen mover paths (target, rival) re-made from the seed (DG.scene is deterministic; checked: info identical)."""
    os.environ.setdefault('DG_PHOTO', str(DATA / 'photo_tex_test/img'))
    sys.path.insert(0, str(VS)); import datagen as DG
    tex = Path(os.environ.get('T31_TEX', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31/tex')) / f'p{os.getpid()}'   # per process: parallel runs must not rewrite the same texture files
    model, geoms, target, rival, info, rng = DG.scene(seed, tex)
    import shutil; shutil.rmtree(tex, ignore_errors=True)
    return target, rival, info


def truth(seq):
    """per frame: mv (bool 640x360 mover pixels, list), ext (hidden-extent bbox x0,y0,x1,y1 or nan), speed (target m/s), unk (bool)."""
    p, kind = _path(seq); z = np.load(p)
    if kind == 'evalset':
        tg = int(z['target_geom']); movers = [tg, tg - 1] if 'rival' in p.stem else [tg]
        sid, sty, ta = z['seg_id'], z['seg_type'], z['target_alone']; n = len(sid)
        mv = (sty == 5) & np.isin(sid, movers)
        ext = np.full((n, 4), np.nan)
        for i in range(n):
            ys, xs = np.nonzero(ta[i])
            if len(xs): ext[i] = xs.min(), ys.min(), xs.max(), ys.max()
        rows = [json.loads(l) for l in open(str(p)[:-4] + '.jsonl')]
        speed = np.array([r.get('true_speed') or 0.0 for r in rows], float)
        unk = np.zeros(n, bool); fps = 15.0
    else:
        lab = z['label']; n = len(lab); seed = int(p.stem[1:])
        target, rival, info = _dg_paths(seed); fps = float(info.get('fps', 15.0))
        assert abs(fps - float(_info(z).get('fps', 15.0))) < 1e-9
        sg = Path('/Users/samsung-pc/MicroduckLab/nav_work/nav/t31/seg') / f'{p.parent.name}_s{seed}.npz'
        if sg.exists():   # dgseg31: full-res mover pixels from a re-run (also while a mover is stopped)
            g = np.load(sg); sh = tuple(g['shape']); un = lambda k: np.unpackbits(g[k])[:int(np.prod(sh))].reshape(sh).astype(bool)
            mv = un('tgt') | un('riv'); half = mv[:, ::2, ::2]; HAVE_SEG = True
        else:
            half = (lab & 7) == 1; mv = np.repeat(np.repeat(half, 2, 1), 2, 2); HAVE_SEG = False
        P = np.array([target['path'](f / fps) for f in range(n)], float)
        speed = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1) * fps]
        speed = np.minimum(speed, 3.0)   # path wrap-arounds (teleports) count as moving
        unk = np.zeros(n, bool)
        if info.get('t13c') and not HAVE_SEG:   # datagen labels a mover stopped >= 0.6 s as still (class 3): its pixels are unknown then
            def still_at(path, t):
                return t >= 0.6 and all(np.linalg.norm(np.asarray(path(t - 0.05 * k)) - np.asarray(path(t - 0.05 * (k + 1)))) < 0.001 for k in range(12))
            for f in range(n):
                if still_at(target['path'], f / fps) or (rival is not None and still_at(rival['path'], f / fps)): unk[f] = True
        tuv = z['target_uv'] * 2.0
        ext = np.full((n, 4), np.nan); last = None
        for i in range(n):
            ys, xs = np.nonzero(half[i])
            if len(xs) >= 10:
                last = (2 * (xs.max() - xs.min() + 1), 2 * (ys.max() - ys.min() + 1)); cx, cy = 2 * xs.mean(), 2 * ys.mean()
            elif last is not None and np.all(np.isfinite(tuv[i])):
                cx, cy = tuv[i]
            else: continue
            ext[i] = cx - last[0] / 2, cy - last[1] / 2, cx + last[0] / 2, cy + last[1] / 2
    still = np.zeros(n); c = 0
    for i in range(n):
        c = c + 1 if speed[i] <= 0.1 else 0; still[i] = c / fps
    return dict(mv=mv, ext=ext, speed=speed, still_s=still, unk=unk, fps=fps, n=n)
