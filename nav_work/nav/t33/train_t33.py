"""t33/train_t33.py NAME EPOCHS: design 055 T33 - fine-tune Be7f against persistent false blobs on still objects.
= t7f/train_e7f.py (same inputs, epi cue after AUG2, data mix, losses) plus:
  * hard negatives: class 2/3 pixels where the FROZEN teacher (TEACHER, default Be7f) has calibrated argmax = moving
    (TR.corrected); their CE weight x HN_W (default 3);
  * distillation: KL(teacher softmax || student softmax) over the 5 classes on every other pixel, weight KD_W (default 1),
    temperature 1 - keeps Be7f's behaviour wherever the new labels do not ask for a change.
Data per epoch: EXTRA_DIRS (default data/datagen_t33:data/datagen_t7f, all scenes) + OLD_PER_EPOCH 45 + GEN_PER_EPOCH 45.
INIT=Be7f, MAX_LR=2e-4 by default. DEV=mps|cpu (default cpu). The epoch row adds hn_frac (share of known pixels) and kd.
Usage: [INIT=Be7f] [TEACHER=Be7f] [HN_W=3] [KD_W=1] [MAX_LR=2e-4] [DEV=cpu] [SMOKE=1] python train_t33.py NAME EPOCHS
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np, torch
import torch.nn.functional as F
VS = Path('/Users/samsung-pc/MicroduckLab/vision-sim')
sys.path.insert(0, str(VS)); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f')
import boundary as B, motion_net as MN, train_boundary as TB, train_motion_net as TR, datagen as DG, epi_cue as EC

IGNORE = 7
H, W = 160, 90


def scene_raw(path):
    """Frames at the net's size, labels, the per-frame sensors' step and floor, K at the net's size."""
    z = np.load(path)
    rgb, lab = z['rgb'], z['label']
    K = z['K_half'].copy(); K[:2] *= W / rgb.shape[2]
    fr = np.stack([cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA) for x in rgb])
    lb = np.stack([DG._half_label(l) if l.shape != (H, W) else l for l in lab])
    return dict(fr=fr, cls=(lb & 7), light=((lb >> 3) & 1), rel=z['rel'], step=z['step'], normal=z['normal'], height=z['height'], K=K)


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

    def f(a, which):
        r = np.random.default_rng([seed, which])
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
    x, c, l, clean = sample(S, f, aug), S['cls'][f], S['light'][f], S['fr'][f]
    if kind == 'train' and rng.random() < 0.5:   # mirror (after the cue; the outline labels from the mirrored picture)
        x, c, l, clean = x[:, ::-1], c[:, ::-1], l[:, ::-1], clean[:, ::-1]
    x, c, l, clean = (np.ascontiguousarray(a) for a in (x, c, l, clean))
    kd, own = B.labels(c, l, clean)   # outline labels from the clean picture (as train_general: before the augmentation)
    kd = kd.copy(); kd[c == IGNORE] = 2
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
    for d in filter(None, os.environ.get('EXTRA_DIRS', 'data/datagen_t33:data/datagen_t7f').split(':')):
        extra += sorted((VS / d).glob('s*.npz'))
    n_old = int(os.environ.get('OLD_PER_EPOCH', '45'))
    gen = sorted((VS / 'data/datagen_gen').glob('s*.npz'))   # the T7n general mix: GEN_PER_EPOCH drawn per epoch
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
    st['stem.0.weight'] = torch.cat([w0, torch.zeros(w0.shape[0], in_ch - w0.shape[1], *w0.shape[2:])], 1)
    net.load_state_dict(st)
    tname = os.environ.get('TEACHER', 'Be7f')
    tck = torch.load(TR.OUT / tname / 'last.pt', map_location='cpu', weights_only=False)
    teacher = MN.MotionNet(width, boundary=True, in_ch=in_ch); teacher.load_state_dict(tck['state']); teacher.eval().to(dev)
    for q in teacher.parameters(): q.requires_grad_(False)
    hn_w, kd_w = float(os.environ.get('HN_W', '3')), float(os.environ.get('KD_W', '1'))
    per_epoch = len(extra) + n_old + n_gen
    steps = epochs * per_epoch * 179 // fstep // TR.BATCH
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(os.environ.get('MAX_LR', '2e-4')), total_steps=steps + 10)
    rng = np.random.default_rng(int(os.environ.get('SEED', '0')))
    out = TR.OUT / name
    assert not (out / 'last.pt').exists(), f'{out} exists: new weights get new names'
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(name=name, width=width, h=H, w=W, boundary=True, class_weights=list(map(float, cw)), light_pos_weight=float(pos_weight),
                kind_weights=list(map(float, wk)), gmac=MN.macs(MN.MotionNet(width, boundary=True, in_ch=in_ch), H, W) / 1e9,
                train_scenes=len(old) + len(extra), old_scenes=len(old), extra_dirs=os.environ.get('EXTRA_DIRS', 'data/datagen_t33:data/datagen_t7f'), gen_per_epoch=n_gen, frame_step=fstep,
                extra_scenes=len(extra), old_per_epoch=n_old, aug2=True, init=init, flow=False, epi=True,
                teacher=tname, hn_w=hn_w, kd_w=kd_w, max_lr=float(os.environ.get('MAX_LR', '2e-4')), t33='KD to teacher except hard negatives (cls 2/3, teacher calibrated argmax moving) CE x hn_w', epi_doc='epi_cue.epi_channels: log1p(max(z1, min(z_long, z_mid)))/4, log1p(conf1)/4; computed after AUG2')
    print(json.dumps(meta), flush=True)
    cw_t = torch.as_tensor(cw, dtype=torch.float32, device=dev); wk_t = torch.as_tensor(wk, dtype=torch.float32, device=dev)
    pw_t = torch.tensor(float(pos_weight), dtype=torch.float32, device=dev)
    pool = Pool(int(os.environ.get('POOL', '3')))
    vrng = np.random.default_rng(1)
    vitems = [(str(p), f, int(vrng.integers(1 << 31)), 'val') for p in val for f in range(1, nframes(str(p)))]
    vx = build(pool, vitems)
    best = -1.0
    for ep in range(epochs):
        net.train(); t0, seen, loss_sum, t_data = time.time(), 0, 0.0, 0.0
        hn_n, kn_n, kd_sum = 0, 0, 0.0
        chosen = extra + [old[i] for i in rng.choice(len(old), min(n_old, len(old)), replace=False)] + [gen[i] for i in rng.choice(len(gen), min(n_gen, len(gen)), replace=False)]
        order = rng.permutation(len(chosen))
        for c0 in range(0, len(order), TR.CHUNK):
            td = time.time()
            items = [(str(chosen[i]), f, int(rng.integers(1 << 31)), 'train') for i in order[c0:c0 + TR.CHUNK] for f in range(1 + int(rng.integers(fstep)), nframes(str(chosen[i])), fstep)]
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
                known = (ct != IGNORE).float()
                with torch.no_grad():
                    tlog, tlight = teacher(xt)[:2]
                    tp, _ = TR.corrected(tlog, tlight, cw, pos_weight)
                    hn = ((ct == 2) | (ct == 3)) & (tp.argmax(1) == 1)
                    tsoft = torch.softmax(tlog, 1)
                ce_px = F.cross_entropy(logits, ct, weight=cw_t, ignore_index=IGNORE, reduction='none')
                mult = 1.0 + (hn_w - 1.0) * hn.float()
                ce = (ce_px * mult).sum() / (cw_t[ct.clamp(max=len(cw) - 1)] * known).sum().clamp(min=1e-6)
                kl = (tsoft * (torch.log(tsoft.clamp(min=1e-8)) - F.log_softmax(logits, 1))).sum(1)
                keep = (~hn).float()
                kd = (kl * keep).sum() / keep.sum().clamp(min=1)
                hn_n += int(hn.sum()); kn_n += int(known.sum()); kd_sum += kd.item() * len(j)
                loss = (ce + kd_w * kd
                        + (F.binary_cross_entropy_with_logits(light[:, 0], lt, pos_weight=pw_t, reduction='none') * known).sum() / known.sum().clamp(min=1)
                        + F.cross_entropy(kind, kt, weight=wk_t) + own_loss)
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
        row = dict(epoch=ep, loss=round(loss_sum / max(seen, 1), 4), kd=round(kd_sum / max(seen, 1), 4), hn_frac=round(hn_n / max(kn_n, 1), 5), val_outline_ap=round(TR.ap_hist(hp, hn), 4),
                   val_moving_ap=round(TR.ap_hist(mp, mn), 4), minutes=round((time.time() - t0) / 60, 1), data_minutes=round(t_data / 60, 1),
                   new_ch_w=round(float(net.stem[0].weight.detach()[:, 7:].abs().mean()), 5), old_ch_w=round(float(net.stem[0].weight.detach()[:, :7].abs().mean()), 5))
        print(json.dumps(row), flush=True)
        if row['val_outline_ap'] > best:
            best = row['val_outline_ap']; torch.save(dict(state=net.state_dict(), meta=meta, epoch=ep, val=row), out / 'best.pt')
        torch.save(dict(state=net.state_dict(), meta=meta, epoch=ep, val=row), out / 'last.pt')
    pool.close()


if __name__ == '__main__':
    main()
