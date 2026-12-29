"""t13e/train_t13e.py NAME EPOCHS: design 055 T13e - t13c/train_t13c.py + domain randomisation flags (train samples only):
AUGX=1 photometric extras (exposure gain 0.6-1.9 log-uniform with clipping p .4, saturation x0.5-1.7 p .4, contrast x0.7-1.5 p .3);
GEOX=1 camera-step errors per sample p GEO_P (default .6): focal error x(1 +- GEO_K, .04), rotation-scale error x(1 +- GEO_R, .08),
pose-vs-picture time offset h in +-GEO_H (.2 frame: rotation vectors blended with the next/previous step) - shared by the sample's
steps; plus per-step independent rotation noise sd = a |w_step| + b per axis, a ~ U(0, GEO_A .3), b ~ U(0, GEO_N .5 deg), and
translation x(1 + N(0, a)). T13e found the twin's camera steps off the pictures by ~18 % of the rotation (sd ~1.2 deg at fast
turns vs ~5 % in datagen) - the main source of the twin's whole-surface false positives; a real robot's IMU/encoder-to-exposure
timing will be off too.
Outputs to vision-sim/models/motion_net/NAME as before.
T13c header: t13c/train_t13c.py NAME EPOCHS: design 055 T13c - t13b/train_t13b.py + DEV, TWIN_DIRS, TWIN_PER_EPOCH, held-out
gen/t7t val scenes (last 6 of each, never trained), KD_W distillation to INIT on non-twin samples, per-epoch checkpoints.
T13b header: t13b/train_t13b.py NAME EPOCHS: design 055 T13b - copy of t7f/train_e7f.py + twin clips (TWIN_DIR, default
data/twin_t13b from t13b/conv_train.py, all clips TWIN_REP times per epoch): their class 6 = static of unknown kind (loss
-log(1 - p_moving), weight NOT_W), 7 = ignore (also for the outline kind); light loss off on 6/7. INIT default Be7f.
Original header: t7f/train_e7f.py NAME EPOCHS: design 055 T7f - net Be7f = Bb + 2 input channels of the parallax-test cue (vision-sim/epi_cue.py:
score = max(z_1frame, min(z_long, z_mid)), 1-frame confidence), warm start from INIT (default Bb) with zero weights on the
new channels (as Bf: train_boundary.py FLOW_IN), train_general.py's data mix and AUG2 photometric augmentation.

The cue is computed per sample AFTER the augmentation, on the augmented pictures (as the robot computes it on its own
camera's pictures): this frame, the frame before, the frame k back (the most recent with the sensors' composed step >= 3 cm,
k <= 6) and k // 2 back - the datagen scenes store every frame and the sensors' step per frame (rel, step, normal, height),
so the long baseline is available for every frame f >= 2 (f = 1: only the frame before -> 1-frame cue). The same photometric
transform goes on all four pictures (each its own pixel noise; exposure difference to 'now' 0.94-1.06 each); the frame
before is carried by the sensors' step after the augmentation. Mirror (p 0.5) after the cue (the cue mirrors with the
pictures). The cue's pool: POOL workers (default 3).

Data per epoch: EXTRA_DIRS (default data/datagen_t7f, all scenes) + OLD_PER_EPOCH (45) drawn from data/datagen (minus the val
seeds 1140-1149) + GEN_PER_EPOCH (45) drawn from data/datagen_gen; every FRAME_STEP-th frame (2, random phase) - CPU budget. Val: seeds 1140-1149, fixed noise (sd NOISE_HALF), same metrics as train_general.py.
Usage: [INIT=Bb] [MAX_LR=5e-4] [EXTRA_DIRS=data/datagen_t7f] [OLD_PER_EPOCH=45] [GEN_PER_EPOCH=45] [FRAME_STEP=2] [POOL=3] python train_e7f.py NAME EPOCHS
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np, torch
import torch.nn.functional as F
VS = Path('/Users/samsung-pc/MicroduckLab/vision-sim')
sys.path.insert(0, str(VS))
import boundary as B, motion_net as MN, train_boundary as TB, train_motion_net as TR, datagen as DG, epi_cue as EC

IGNORE = 7
AUGX = os.environ.get('AUGX', '0') == '1'
GEOX = os.environ.get('GEOX', '0') == '1'
GEO_P, GEO_K, GEO_R, GEO_H, GEO_N, GEO_A = (float(os.environ.get(k, d)) for k, d in (('GEO_P', '.6'), ('GEO_K', '.04'), ('GEO_R', '.08'), ('GEO_H', '.2'), ('GEO_N', '.5'), ('GEO_A', '.3')))
H, W = 160, 90


def scene_raw(path):
    """Frames at the net's size, labels, the per-frame sensors' step and floor, K at the net's size."""
    z = np.load(path)
    rgb, lab = z['rgb'], z['label']
    K = z['K_half'].copy(); K[:2] *= W / rgb.shape[2]
    fr = np.stack([cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA) for x in rgb])
    lb = np.stack([(_twin_half(l) if 'twin_t13' in str(path) else DG._half_label(l)) if l.shape != (H, W) else l for l in lab])
    return dict(fr=fr, cls=(lb & 7), light=((lb >> 3) & 1), rel=z['rel'], step=z['step'], normal=z['normal'], height=z['height'], K=K)


def _twin_half(l):
    """T13b twin labels (classes 1/3/6/7, no light bit) to the net's size: ignore wins, then moving, then still, else 6."""
    b = l.reshape(l.shape[0] // 2, 2, l.shape[1] // 2, 2).transpose(0, 2, 1, 3).reshape(l.shape[0] // 2, l.shape[1] // 2, 4)
    return np.where((b == 7).any(-1), 7, np.where((b == 1).sum(-1) >= 2, 1, np.where((b == 3).sum(-1) >= 2, 3, 6))).astype(np.uint8)


def photometric(rng):
    """One AUG2 draw (train_general.augment2): returns a function picture(float32, which) -> float32 (which 0 = now)."""
    col = rng.random() < 0.5
    perm, cast = rng.permutation(3), rng.uniform(0.8, 1.2, 3).astype(np.float32)
    gray = col and rng.random() < 0.2
    gam, gain = rng.uniform(0.7, 1.4), rng.uniform(0.8, 1.2)
    blur = float(rng.uniform(0.3, 1.0)) if rng.random() < 0.3 else 0.0
    sd = rng.uniform(0.5, 4.0)
    q = int(rng.integers(50, 96)) if rng.random() < 0.3 else 0
    seed = int(rng.integers(1 << 31))
    xg = xs = xc = 1.0
    if AUGX:
        if rng.random() < 0.4: xg = float(np.exp(rng.uniform(np.log(0.6), np.log(1.9))))
        if rng.random() < 0.4: xs = float(rng.uniform(0.5, 1.7))
        if rng.random() < 0.3: xc = float(rng.uniform(0.7, 1.5))

    def f(a, which):
        r = np.random.default_rng([seed, which])
        if xs != 1.0 or xc != 1.0:
            g = (a * np.array([0.299, 0.587, 0.114], np.float32)).sum(-1, keepdims=True)
            a = g + xs * (a - g)
            a = (a - 128.0) * xc + 128.0
        if xg != 1.0:
            a = np.clip(a, 0, 255) * xg
        if col:
            a = a[..., perm] * cast
            if gray:
                a = np.repeat((a * np.array([0.299, 0.587, 0.114], np.float32)).sum(-1, keepdims=True), 3, -1)
        a = 255 * (np.clip(a, 0, 255) / 255) ** gam * gain * (1.0 if which == 0 else r.uniform(0.94, 1.06))
        if blur:
            a = cv2.GaussianBlur(a, (0, 0), blur)
        a = np.clip(a + r.normal(0, sd, a.shape), 0, 255)
        if q:
            a = cv2.imdecode(cv2.imencode('.jpg', a.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_UNCHANGED).astype(np.float32)
        return a.astype(np.uint8)
    return f


def plain_noise(rng):
    seed = int(rng.integers(1 << 31)); gain = rng.uniform(0.8, 1.2)

    def f(a, which):
        r = np.random.default_rng([seed, which])
        return np.clip(a * gain * (1.0 if which == 0 else r.uniform(0.97, 1.03)) + r.normal(0, TR.NOISE_HALF, a.shape), 0, 255).astype(np.uint8)
    return f


def geo_perturb(S, f, rng):
    """T13e GEOX: the sensors' steps 1..f and K with one shared calibration / timing error (train samples only)."""
    K = S['K'].copy(); ks = 1 + rng.uniform(-GEO_K, GEO_K); K[0, 0] *= ks; K[1, 1] *= ks
    ra = 1 + rng.uniform(-GEO_R, GEO_R); h = rng.uniform(-GEO_H, GEO_H); nsd = np.radians(rng.uniform(0, GEO_N)); pa = rng.uniform(0, GEO_A)
    n = len(S['rel']); w = np.array([cv2.Rodrigues(np.asarray(r, np.float64))[0][:, 0] for r in S['rel'][:min(f + 2, n)]])
    st = np.asarray(S['step'][:min(f + 2, n)], np.float64)
    j = np.arange(len(w)); nb = np.clip(j + (1 if h > 0 else -1), 1, len(w) - 1)
    w2 = (1 - abs(h)) * w + abs(h) * w[nb]; t2 = (1 - abs(h)) * st + abs(h) * st[nb]
    sd = (pa * np.linalg.norm(w2, axis=1, keepdims=True) + nsd) * np.ones_like(w2)   # error grows with the step's rotation
    w2 = ra * w2 + rng.normal(0, 1, w2.shape) * sd
    t2 = t2 * (1 + rng.normal(0, max(pa, 1e-9), t2.shape))
    rel = np.array(S['rel'], np.float64).copy(); step = np.array(S['step'], np.float64).copy()
    for i in range(1, len(w)):
        rel[i] = cv2.Rodrigues(w2[i])[0]; step[i] = t2[i]
    return dict(S, rel=rel, step=step, K=K)


def sample(S, f, aug):
    """One training input (h, w, 9) float32 for frame f of scene S, with the transform aug."""
    fr, K = S['fr'], S['K']
    back = [(S['rel'][j], S['step'][j]) for j in range(f, 0, -1)]
    k, Rk, tk = EC.long_pair(back)
    now = aug(fr[f].astype(np.float32), 0); prev = aug(fr[f - 1].astype(np.float32), 1)
    past = mid = None
    if k >= 2:
        past = (aug(fr[f - k].astype(np.float32), 2), Rk, tk, S['normal'][f - k], float(S['height'][f - k]))
        m = k // 2
        if m >= 2:
            Rm, tm = EC.compose(list(reversed(back[:m])))
            mid = (aug(fr[f - m].astype(np.float32), 3), Rm, tm, S['normal'][f - m], float(S['height'][f - m]))
    R1, t1, n1, h1 = S['rel'][f], S['step'][f], S['normal'][f - 1], float(S['height'][f - 1])
    pc, valid = MN.carried(prev, R1, t1, n1, h1, K)
    ex = EC.epi_channels(now, prev, R1, t1, n1, h1, K, past, mid)
    return np.concatenate([now / 255.0, pc / 255.0, valid[..., None], ex], -1).astype(np.float32)


_SC = {}
_NF = {}


def nframes(path):
    if path not in _NF:
        _NF[path] = int(np.load(path)['rel'].shape[0])
    return _NF[path]


def _work(args):
    path, f, seed, kind = args
    if path not in _SC:
        if len(_SC) > 8: _SC.clear()
        _SC[path] = scene_raw(path)
    S = _SC[path]
    rng = np.random.default_rng(seed)
    aug = photometric(rng) if kind == 'train' else plain_noise(rng)
    if kind == 'train' and GEOX and rng.random() < GEO_P:
        S = geo_perturb(S, f, rng)
    x, c, l, clean = sample(S, f, aug), S['cls'][f], S['light'][f], S['fr'][f]
    if kind == 'train' and rng.random() < 0.5:   # mirror (after the cue; the outline labels from the mirrored picture)
        x, c, l, clean = x[:, ::-1], c[:, ::-1], l[:, ::-1], clean[:, ::-1]
    x, c, l, clean = (np.ascontiguousarray(a) for a in (x, c, l, clean))
    kd, own = B.labels(c, l, clean)   # outline labels from the clean picture (as train_general: before the augmentation)
    kd = kd.copy(); kd[c == IGNORE] = 255 if 'twin_t13' in path else 2
    return x.astype(np.float16), c, l, kd.astype(np.uint8), own.astype(np.float16)


def build(pool, items):
    out = pool.map(_work, items, chunksize=16)
    return tuple(np.stack([o[i] for o in out]) for i in range(5))


def main():
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '4')))
    name, epochs = sys.argv[1], int(sys.argv[2])
    width = 16; dev = torch.device(os.environ.get('DEV', 'cpu'))
    paths = sorted(TR.DATA.glob('s*.npz'))
    old = [p for p in paths if int(p.stem[1:]) not in TR.VAL_SEEDS]
    val = [p for p in paths if int(p.stem[1:]) in TR.VAL_SEEDS]
    extra = []
    for d in filter(None, os.environ.get('EXTRA_DIRS', 'data/datagen_t7f').split(':')):
        ex = sorted((VS / d).glob('s*.npz'))
        extra += ex[:-6] if d.endswith(('datagen_t7t', 'datagen_t13c')) else ex
    n_old = int(os.environ.get('OLD_PER_EPOCH', '45'))
    gen = sorted((VS / 'data/datagen_gen').glob('s*.npz'))[:-6]   # T13c: last 6 held out for validation
    n_gen = int(os.environ.get('GEN_PER_EPOCH', '45'))
    fstep = int(os.environ.get('FRAME_STEP', '2'))          # every 2nd frame of a scene per epoch (random phase): CPU time
    if os.environ.get('SMOKE'):
        old, extra, val, n_old, gen, n_gen = old[:2], extra[:2], val[:1], 2, gen[:2], 1
    init = os.environ.get('INIT', 'Be7f')
    m0 = torch.load(TR.OUT / init / 'last.pt', map_location='cpu', weights_only=False)
    cw, pos_weight, wk = np.array(m0['meta']['class_weights']), float(m0['meta']['light_pos_weight']), np.array(m0['meta']['kind_weights'])
    in_ch = MN.IN_CH + EC.EPI_CH
    net = MN.MotionNet(width, boundary=True, in_ch=in_ch).to(dev)
    st = m0['state']; w0 = st['stem.0.weight']
    if w0.shape[1] < in_ch: st['stem.0.weight'] = torch.cat([w0, torch.zeros(w0.shape[0], in_ch - w0.shape[1], *w0.shape[2:])], 1)
    net.load_state_dict(st)
    kd_w = float(os.environ.get('KD_W', '0'))
    if kd_w > 0:
        teacher = MN.MotionNet(width, boundary=True, in_ch=in_ch).to(dev); teacher.load_state_dict(st); teacher.eval()
        for p_ in teacher.parameters(): p_.requires_grad_(False)
    twin = [p for d in os.environ.get('TWIN_DIRS', 'data/twin_t13b').split(':') for p in sorted((VS / d).glob('*.npz'))]
    tw_n = int(os.environ.get('TWIN_PER_EPOCH', '0')) or len(twin)
    if os.environ.get('SMOKE'): twin = twin[:3]
    twin_rep = int(os.environ.get('TWIN_REP', '1'))
    tw_step = int(os.environ.get('TWIN_STEP', '1'))
    per_frames = (len(extra) + n_old + n_gen) * 179 // fstep + min(tw_n, len(twin)) * twin_rep * 23 // tw_step
    steps = epochs * per_frames // TR.BATCH
    not_w = float(os.environ.get('NOT_W', '1.0'))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(os.environ.get('MAX_LR', '5e-4')), total_steps=steps + 10)
    rng = np.random.default_rng(int(os.environ.get('SEED', '0')))
    out = TR.OUT / name
    assert not (out / 'last.pt').exists(), f'{out} exists: new weights get new names'
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(name=name, width=width, h=H, w=W, boundary=True, class_weights=list(map(float, cw)), light_pos_weight=float(pos_weight),
                kind_weights=list(map(float, wk)), gmac=MN.macs(MN.MotionNet(width, boundary=True, in_ch=in_ch), H, W) / 1e9,
                twin_clips=len(twin), twin_per_epoch=tw_n, kd_w=float(os.environ.get('KD_W', '0')), max_lr=float(os.environ.get('MAX_LR', '5e-4')), twin_dirs=os.environ.get('TWIN_DIRS', 'data/twin_t13b'), twin_rep=twin_rep, not_w=not_w, train_scenes=len(old) + len(extra), old_scenes=len(old), extra_dirs=os.environ.get('EXTRA_DIRS', 'data/datagen_t7f'), gen_per_epoch=n_gen, frame_step=fstep,
                extra_scenes=len(extra), old_per_epoch=n_old, aug2=True, init=init, flow=False, epi=True,
                augx=AUGX, geox=GEOX, geo=[GEO_P, GEO_K, GEO_R, GEO_H, GEO_N, GEO_A], epi_doc='epi_cue.epi_channels: log1p(max(z1, min(z_long, z_mid)))/4, log1p(conf1)/4; computed after AUG2')
    print(json.dumps(meta), flush=True)
    cw_t = torch.as_tensor(cw, dtype=torch.float32, device=dev); wk_t = torch.as_tensor(wk, dtype=torch.float32, device=dev)
    pw_t = torch.tensor(float(pos_weight), dtype=torch.float32, device=dev)
    cw_static = float(np.mean(cw[[0, 2, 3]]))
    pool = Pool(int(os.environ.get('POOL', '3')))
    vrng = np.random.default_rng(1)
    vitems = [(str(p), f, int(vrng.integers(1 << 31)), 'val') for p in val for f in range(1, nframes(str(p)))]
    vx = build(pool, vitems)
    best = -1.0
    for ep in range(epochs):
        net.train(); t0, seen, loss_sum, t_data = time.time(), 0, 0.0, 0.0
        chosen = extra + [old[i] for i in rng.choice(len(old), min(n_old, len(old)), replace=False)] + [gen[i] for i in rng.choice(len(gen), min(n_gen, len(gen)), replace=False)] + [twin[i] for i in rng.choice(len(twin), min(tw_n, len(twin)), replace=False)] * twin_rep
        order = rng.permutation(len(chosen))
        for c0 in range(0, len(order), TR.CHUNK):
            td = time.time()
            items = [(str(chosen[i]), f, int(rng.integers(1 << 31)), 'train') for i in order[c0:c0 + TR.CHUNK] for f in range(1 + int(rng.integers(tw_step if 'twin_t13' in str(chosen[i]) else fstep)), nframes(str(chosen[i])), tw_step if 'twin_t13' in str(chosen[i]) else fstep)]
            X, C, L, KD, OW = build(pool, items)
            t_data += time.time() - td
            idx = rng.permutation(len(X))
            for b in range(0, len(idx) - TR.BATCH + 1, TR.BATCH):
                j = idx[b:b + TR.BATCH]
                x, c, l, k, o = X[j].astype(np.float32), C[j], L[j], KD[j].astype(np.int64), OW[j].astype(np.float32)
                xt = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(dev)
                ct = torch.from_numpy(c).long().to(dev); lt = torch.from_numpy(l).float().to(dev)
                kt = torch.from_numpy(k).long().to(dev); ot = torch.from_numpy(o).permute(0, 3, 1, 2).to(dev)
                logits, light, kind, own = net(xt)
                on = kt == 0
                own_n = F.normalize(own, dim=1)
                own_loss = (1 - (own_n * ot).sum(1))[on].mean() if on.any() else own.sum() * 0
                notm = ct == 6
                valid = (ct != IGNORE) & ~notm
                known = valid.float()
                ce = F.cross_entropy(logits, torch.where(valid, ct, torch.full_like(ct, IGNORE)), weight=cw_t, ignore_index=IGNORE, reduction='sum')
                n_ce = (cw_t[torch.where(valid, ct, torch.zeros_like(ct))] * known).sum()
                if notm.any():   # twin 'static, kind unknown': -log(1 - p_moving) = -log sum of the static classes
                    ls = torch.log_softmax(logits, 1)
                    nm = -torch.logsumexp(torch.cat([ls[:, :1], ls[:, 2:]], 1), 1)[notm]
                    ce = ce + not_w * cw_static * nm.sum(); n_ce = n_ce + cw_static * notm.sum()
                loss = (ce / n_ce.clamp(min=1e-6)
                        + (F.binary_cross_entropy_with_logits(light[:, 0], lt, pos_weight=pw_t, reduction='none') * known).sum() / known.sum().clamp(min=1)
                        + F.cross_entropy(kind, kt, weight=wk_t, ignore_index=255) + own_loss)
                if kd_w > 0:   # learning without forgetting: class softmax of INIT on non-twin samples (T = 2)
                    simm = ~notm.flatten(1).any(1)
                    if simm.any():
                        with torch.no_grad(): tl = teacher(xt[simm])[0]
                        loss = loss + kd_w * 4.0 * F.kl_div(F.log_softmax(logits[simm] / 2, 1), F.log_softmax(tl / 2, 1), log_target=True, reduction='none').sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                if sched.last_epoch < steps: sched.step()
                loss_sum += loss.item() * len(j); seen += len(j)
        net.eval()
        hp, hn, mp, mn = np.zeros(1000), np.zeros(1000), np.zeros(1000), np.zeros(1000)
        X, C, L, KD, _OW = vx
        with torch.no_grad():
            for b in range(0, len(X), 32):
                xs, cs, k = X[b:b + 32].astype(np.float32), C[b:b + 32], KD[b:b + 32]
                logits, light, kind, own = net(torch.from_numpy(xs).permute(0, 3, 1, 2).contiguous().to(dev))
                p0 = TB.calibrated_kind(kind, wk)[:, 0].cpu().numpy()
                hp += np.histogram(p0[k == 0], 1000, (0, 1))[0]; hn += np.histogram(p0[k != 0], 1000, (0, 1))[0]
                p, _ = TR.corrected(logits, light, cw, pos_weight)
                pm = p[:, 1].cpu().numpy()
                mp += np.histogram(pm[cs == 1], 1000, (0, 1))[0]; mn += np.histogram(pm[cs != 1], 1000, (0, 1))[0]
        row = dict(epoch=ep, loss=round(loss_sum / max(seen, 1), 4), val_outline_ap=round(TR.ap_hist(hp, hn), 4),
                   val_moving_ap=round(TR.ap_hist(mp, mn), 4), minutes=round((time.time() - t0) / 60, 1), data_minutes=round(t_data / 60, 1),
                   new_ch_w=round(float(net.stem[0].weight.detach()[:, 7:].abs().mean()), 5), old_ch_w=round(float(net.stem[0].weight.detach()[:, :7].abs().mean()), 5))
        print(json.dumps(row), flush=True)
        if row['val_outline_ap'] > best:
            best = row['val_outline_ap']; torch.save(dict(state={k: v.cpu() for k, v in net.state_dict().items()}, meta=meta, epoch=ep, val=row), out / 'best.pt')
        sd = {k: v.cpu() for k, v in net.state_dict().items()}
        torch.save(dict(state=sd, meta=meta, epoch=ep, val=row), out / 'last.pt'); torch.save(dict(state=sd, meta=meta, epoch=ep, val=row), out / f'ep{ep}.pt')
    pool.close()


if __name__ == '__main__':
    main()
