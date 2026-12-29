"""t23/train_t23.py NAME EPOCHS: design 055 T23 - temporal persistence in the motion net.
= t13e/train_t13e.py (GEOX / AUGX / KD, its data mix, imported) + input channel 10 = the prior (t23/prior23.py: previous net frame's
calibrated p(moving), carried by the composed camera steps of the 2 camera frames since then). The new channel's stem weights start at
zero (epoch 0 = INIT exactly).
Per epoch, interleaved chunks:
 (a) recurrent clips from the T23 scenes (T23_DIR, t23/datagen_t23.py: inst / mpos per frame): CLIPS_PER_SCENE (2) clips of L (32) net
     frames, stride 2 camera frames (as h2), random start/parity; one photometric draw, one GEOX draw (camera-step error on the carried
     frame AND on the prior's warp) and one mirror per clip. The prior of net frame j is the net's own DETACHED calibrated p(moving) of
     net frame j-1 (zero at j = 0; zeroed with p PDROP .1 per step), max'ed with spurious blobs (p SPUR_P .3, 1-3 gaussians on
     never-moved surfaces, labels unchanged = 'do not keep what never moved') and shifted by a random +-PJIT px (p .3).
     Labels: soft decay (prior23.mover_q): moving movers 1; slowed/stopped movers q = 0.5 ** (t_still / 3 s) on 'moving', 1 - q on
     'still thing' (q 0 after 6 s; never moved 0). KD to INIT only on pixels > 3 net px away from any mover.
 (b) single frames of the T13e mix (EXTRA_DIRS + OLD_PER_EPOCH + GEN_PER_EPOCH at FRAME_STEP_OLD), prior zero (p .5) or spurious blobs
     only (labels unchanged), KD everywhere.
Val per epoch: TR val seeds (zero prior) moving AP; T23 val scenes (T23_VAL) run recurrently over the whole scene (both parities):
moving recall, stopped (< 3 s) recall, long-still (> 6 s) flagged, background FP (calibrated argmax, pixels).
Outputs vision-sim/models/motion_net/NAME/{ep*,last}.pt, meta prior=True, in_ch 10."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np, torch, cv2
import torch.nn.functional as F
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23')
import train_t13e as T13
from train_t13e import TR, MN, B, TB, DG, EC, VS
import prior23 as P

L_CLIP = int(os.environ.get('L_CLIP', '32')); CPS = int(os.environ.get('CLIPS_PER_SCENE', '2'))
PDROP, SPUR_P, PJIT = float(os.environ.get('PDROP', '.1')), float(os.environ.get('SPUR_P', '.3')), float(os.environ.get('PJIT', '1.5'))
FSO = int(os.environ.get('FRAME_STEP_OLD', '6'))
T23_DIR = os.environ.get('T23_DIR', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23/data/train')
T23_VAL = os.environ.get('T23_VAL', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23/data/val')
IN_CH = MN.IN_CH + EC.EPI_CH + 1
H, W = P.H, P.W
_SX = {}


def scene23(path):
    if path not in _SX:
        if len(_SX) > 6: _SX.clear()
        S = T13.scene_raw(path)
        z = np.load(path)
        q, ts, sp = P.mover_q(z['mpos'], z['walker'], float(z['fps']))
        S['inst'] = np.stack([P.inst_net(z['inst'][f], S['cls'][f]) for f in range(len(S['cls']))])
        S['q'], S['ts'], S['sp'] = q, ts, sp
        _SX[path] = S
    return _SX[path]


def frame_labels(S, f):
    """cls_eff (boundary labels), qmap (-1 = hard label from cls; else soft q on moving / 1 - q on still), kd mask, never-moved mask."""
    c = S['cls'][f].copy(); inst = S['inst'][f]; qm = np.full(c.shape, -1.0, np.float32)
    for k in (1, 2):
        m = inst == k
        if m.any():
            qm[m] = S['q'][f, k - 1]
            c[m] = 1 if S['q'][f, k - 1] >= 0.5 else 3
    c[(S['cls'][f] == 1) & (inst == 0)] = 1
    near = cv2.dilate(((S['cls'][f] == 1) | (inst > 0)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return c, qm, ~near


def _clip(args):
    path, f0, seed, kind = args
    S = scene23(path); rng = np.random.default_rng(seed)
    aug = T13.photometric(rng) if kind == 'train' else T13.plain_noise(rng)
    fl = [f0 + 2 * j for j in range(L_CLIP)] if kind == 'train' else list(range(f0, len(S['cls']), 2))
    if kind == 'train' and T13.GEOX and rng.random() < T13.GEO_P:
        S = T13.geo_perturb(S, fl[-1], rng)
    mir = kind == 'train' and rng.random() < 0.5
    X, C, Lt, KD, OW, QM, KM, HP, SP = [], [], [], [], [], [], [], [], []
    for j, f in enumerate(fl):
        x = T13.sample(S, f, aug); c, qm, nev = frame_labels(S, f); l = S['light'][f]; clean = S['fr'][f]
        H1 = P.hom(S['rel'][f], S['step'][f], S['normal'][f - 1], S['height'][f - 1], S['K'])
        H2 = P.hom(S['rel'][f - 1], S['step'][f - 1], S['normal'][f - 2], S['height'][f - 2], S['K']) if f >= 2 else np.eye(3)
        Hc = H1 @ H2
        sp = P.spurious(rng, nev) if (kind == 'train' and rng.random() < SPUR_P) else np.zeros((H, W), np.float32)
        if mir:
            x, c, l, clean, qm, nev, sp = (a[:, ::-1] for a in (x, c, l, clean, qm, nev, sp)); Hc = P.MIRROR @ Hc @ P.MIRROR
        if kind == 'train' and rng.random() < 0.3:
            Hc = np.array([[1, 0, rng.uniform(-PJIT, PJIT)], [0, 1, rng.uniform(-PJIT, PJIT)], [0, 0, 1]]) @ Hc
        x, c, l, clean, qm, nev, sp = (np.ascontiguousarray(a) for a in (x, c, l, clean, qm, nev, sp))
        kd, own = B.labels(c, l, clean)
        X.append(x.astype(np.float16)); C.append(c); Lt.append(l); KD.append(kd.astype(np.uint8)); OW.append(own.astype(np.float16))
        QM.append(qm.astype(np.float16)); KM.append(nev); HP.append(np.linalg.inv(Hc).astype(np.float32)); SP.append(sp.astype(np.float16))
    return tuple(np.stack(a) for a in (X, C, Lt, KD, OW, QM, KM, HP, SP))


def _single(args):
    path, f, seed = args
    x, c, l, kd, own = T13._work((path, f, seed, 'train'))
    rng = np.random.default_rng([seed, 23])
    sp = P.spurious(rng, (c != 1) & (c != T13.IGNORE)) if rng.random() < 0.5 else np.zeros((H, W), np.float32)
    return x, c, l, kd, own, sp.astype(np.float16)


def warp_t(prior, Hinv, dev):
    """prior (b, 1, h, w) carried: output pixel p samples prior at Hinv p (pixel coords, align_corners=True), zero outside."""
    b = prior.shape[0]
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
    pts = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)                       # (hw, 3)
    src = torch.einsum('bij,nj->bni', Hinv, pts)                                              # (b, hw, 3)
    z = src[..., 2:3]; ok = z.abs() > 1e-6
    uv = torch.where(ok, src[..., :2] / torch.where(ok, z, torch.ones_like(z)), torch.full_like(src[..., :2], -1e4))
    g = torch.stack([2 * uv[..., 0] / (W - 1) - 1, 2 * uv[..., 1] / (H - 1) - 1], -1).reshape(b, H, W, 2)
    return F.grid_sample(prior, g, mode='bilinear', padding_mode='zeros', align_corners=True)


class Loss:
    def __init__(self, cw, wk, pw, dev, kd_w, teacher):
        self.cw = torch.as_tensor(cw, dtype=torch.float32, device=dev); self.wk = torch.as_tensor(wk, dtype=torch.float32, device=dev)
        self.pw = torch.tensor(float(pw), dtype=torch.float32, device=dev); self.kd_w, self.teacher, self.dev = kd_w, teacher, dev

    def __call__(self, net, xt, ct, lt, kt, ot, qm, km):
        logits, light, kind, own = net(xt)
        on = kt == 0
        own_n = F.normalize(own, dim=1)
        own_loss = (1 - (own_n * ot).sum(1))[on].mean() if on.any() else own.sum() * 0
        valid = ct != T13.IGNORE
        y = F.one_hot(torch.where(valid, ct, torch.zeros_like(ct)), MN.N_CLASS).permute(0, 3, 1, 2).float()
        soft = qm >= 0
        if soft.any():
            q = qm.clamp(min=0)
            ys = torch.zeros_like(y); ys[:, 1] = q; ys[:, 3] = 1 - q
            y = torch.where(soft[:, None], ys, y)
        y = y * valid[:, None].float()
        wy = y * self.cw[None, :, None, None]
        ls = torch.log_softmax(logits, 1)
        ce = -(wy * ls).sum() / wy.sum().clamp(min=1e-6)
        known = valid.float()
        loss = (ce + (F.binary_cross_entropy_with_logits(light[:, 0], lt, pos_weight=self.pw, reduction='none') * known).sum() / known.sum().clamp(min=1)
                + F.cross_entropy(kind, kt, weight=self.wk, ignore_index=255) + own_loss)
        if self.kd_w > 0:
            with torch.no_grad(): tl = self.teacher(xt[:, :IN_CH - 1])[0]
            kl = F.kl_div(F.log_softmax(logits / 2, 1), F.log_softmax(tl / 2, 1), log_target=True, reduction='none').sum(1)
            kmf = km.float()
            loss = loss + self.kd_w * 4.0 * (kl * kmf).sum() / kmf.sum().clamp(min=1)
        return loss, logits, light


def cal_moving(logits, cw):
    p = torch.softmax(logits, 1) / torch.as_tensor(cw, dtype=logits.dtype, device=logits.device)[None, :, None, None]
    return p / p.sum(1, keepdim=True)


def main():
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '2')))
    name, epochs = sys.argv[1], int(sys.argv[2])
    width = 16; dev = torch.device(os.environ.get('DEV', 'mps'))
    paths = sorted(TR.DATA.glob('s*.npz'))
    old = [p for p in paths if int(p.stem[1:]) not in TR.VAL_SEEDS]; val = [p for p in paths if int(p.stem[1:]) in TR.VAL_SEEDS]
    extra = []
    for d in filter(None, os.environ.get('EXTRA_DIRS', 'data/datagen_t7f').split(':')):
        ex = sorted((VS / d).glob('s*.npz')); extra += ex[:-6] if d.endswith(('datagen_t7t', 'datagen_t13c')) else ex
    n_old = int(os.environ.get('OLD_PER_EPOCH', '45')); gen = sorted((VS / 'data/datagen_gen').glob('s*.npz'))[:-6]; n_gen = int(os.environ.get('GEN_PER_EPOCH', '90'))
    t23 = sorted(Path(T23_DIR).glob('s*.npz')); t23v = sorted(Path(T23_VAL).glob('s*.npz'))
    if os.environ.get('SMOKE'):
        old, extra, val, n_old, gen, n_gen, t23, t23v = old[:2], extra[:1], val[:1], 1, gen[:2], 1, t23[:4], t23v[:1]
    init = os.environ.get('INIT', 'Et13e3')
    m0 = torch.load(TR.OUT / init / 'last.pt', map_location='cpu', weights_only=False)
    cw, pw, wk = np.array(m0['meta']['class_weights']), float(m0['meta']['light_pos_weight']), np.array(m0['meta']['kind_weights'])
    net = MN.MotionNet(width, boundary=True, in_ch=IN_CH).to(dev)
    st = {k: v.clone() for k, v in m0['state'].items()}; w0 = st['stem.0.weight']
    st['stem.0.weight'] = torch.cat([w0, torch.zeros(w0.shape[0], IN_CH - w0.shape[1], *w0.shape[2:])], 1)
    net.load_state_dict(st)
    kd_w = float(os.environ.get('KD_W', '1'))
    teacher = MN.MotionNet(width, boundary=True, in_ch=IN_CH - 1).to(dev); teacher.load_state_dict(m0['state']); teacher.eval()
    for p_ in teacher.parameters(): p_.requires_grad_(False)
    LS = Loss(cw, wk, pw, dev, kd_w, teacher)
    nfr = lambda p: T13.nframes(str(p))
    single_n = sum((nfr(p) - 1) // FSO for p in extra) + (n_old + n_gen) * 179 // FSO
    clip_n = len(t23) * CPS * L_CLIP
    steps = epochs * (single_n + clip_n) // TR.BATCH
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(os.environ.get('MAX_LR', '2e-4')), total_steps=steps + 50)
    rng = np.random.default_rng(int(os.environ.get('SEED', '0')))
    out = TR.OUT / name
    assert not (out / 'last.pt').exists(), f'{out} exists'
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(m0['meta']); meta.update(name=name, init=init, prior=True, in_ch=IN_CH, t23=dict(L=L_CLIP, cps=CPS, pdrop=PDROP, spur=SPUR_P, pjit=PJIT, fso=FSO,
                t23_scenes=len(t23), v_move=P.V_MOVE, half_life=P.HALF_LIFE, q_cut=P.Q_CUT, label='soft decay q=0.5**(t_still/3s), 0 after 6 s'),
                augx=T13.AUGX, geox=T13.GEOX, extra_dirs=os.environ.get('EXTRA_DIRS', 'data/datagen_t7f'), old_per_epoch=n_old, gen_per_epoch=n_gen, frame_step=FSO, extra_scenes=len(extra), twin_clips=0, twin_dirs='none', geo=[T13.GEO_P, T13.GEO_K, T13.GEO_R, T13.GEO_H, T13.GEO_N, T13.GEO_A], kd_w=kd_w, max_lr=float(os.environ.get('MAX_LR', '2e-4')),
                prior_doc='input ch 10 = previous net frame (2 camera frames back) calibrated p(moving) at net size, carried by composed floor homographies; 0 at start/gap')
    print(json.dumps({k: v for k, v in meta.items() if k not in ('class_weights',)}), 'steps', steps, flush=True)
    pool = Pool(int(os.environ.get('POOL', '4')))
    vrng = np.random.default_rng(1)
    vx = T13.build(pool, [(str(p), f, int(vrng.integers(1 << 31)), 'val') for p in val for f in range(1, nfr(p))])
    vclips = pool.map(_clip, [(str(p), f0, 1000 + i, 'val') for i, p in enumerate(t23v) for f0 in (2, 3)], chunksize=1)

    def run_val(ep_row):
        net.eval()
        mp, mn = np.zeros(1000), np.zeros(1000)
        X, C = vx[0], vx[1]
        with torch.no_grad():
            for b in range(0, len(X), 32):
                xs = torch.from_numpy(X[b:b + 32].astype(np.float32)).permute(0, 3, 1, 2).to(dev)
                xs = torch.cat([xs, torch.zeros_like(xs[:, :1])], 1)
                lo, li = net(xs)[:2]; pr, _ = TR.corrected(lo, li, cw, pw); pm = pr[:, 1].cpu().numpy(); cs = C[b:b + 32]
                mp += np.histogram(pm[cs == 1], 1000, (0, 1))[0]; mn += np.histogram(pm[cs != 1], 1000, (0, 1))[0]
            acc = dict(mov=[0, 0], stop3=[0, 0], still6=[0, 0], bg=[0, 0])
            for (Xc, Cc, _l, _k, _o, QM, KM, HP, _s) in vclips:
                prior = torch.zeros(1, 1, H, W, device=dev)
                for j in range(len(Xc)):
                    xt = torch.from_numpy(Xc[j:j + 1].astype(np.float32)).permute(0, 3, 1, 2).to(dev)
                    if j > 0: prior = warp_t(prior, torch.from_numpy(HP[j:j + 1]).to(dev), dev)
                    lo = net(torch.cat([xt, prior], 1))[0]; p = cal_moving(lo, cw); prior = p[:, 1:2]
                    pred = (p[0].argmax(0) == 1).cpu().numpy(); q = QM[j].astype(np.float32); c = Cc[j]
                    for k, m in (('mov', q >= 0.999), ('stop3', (q > 0.5) & (q < 0.999)), ('still6', (q == 0) & (c == 3) & ~KM[j]), ('bg', KM[j])):
                        acc[k][0] += int(pred[m].sum()); acc[k][1] += int(m.sum())
        ep_row.update(val_moving_ap=round(TR.ap_hist(mp, mn), 4), **{f't23_{k}': round(100 * a / max(b, 1), 2) for k, (a, b) in acc.items()},
                      **{f'n_{k}': b for k, (a, b) in acc.items()})
        return ep_row

    print(json.dumps(run_val(dict(epoch=-1))), flush=True)
    for ep in range(epochs):
        net.train(); t0, seen, loss_sum, t_data = time.time(), 0, 0.0, 0.0
        chosen = extra + [old[i] for i in rng.choice(len(old), min(n_old, len(old)), replace=False)] + [gen[i] for i in rng.choice(len(gen), min(n_gen, len(gen)), replace=False)]
        sitems = [(str(p), f, int(rng.integers(1 << 31))) for p in chosen for f in range(1 + int(rng.integers(FSO)), nfr(p), FSO)]
        sitems = [sitems[i] for i in rng.permutation(len(sitems))]
        citems = [(str(p), int(rng.integers(2, nfr(p) - 2 * L_CLIP + 1)), int(rng.integers(1 << 31)), 'train') for p in t23 for _ in range(CPS)]
        citems = [citems[i] for i in rng.permutation(len(citems))]
        nb_c = max(1, len(citems) // TR.BATCH); per_s = int(np.ceil(len(sitems) / nb_c))
        for cb in range(nb_c):
            # (b) single frames
            td = time.time(); so = pool.map(_single, sitems[cb * per_s:(cb + 1) * per_s], chunksize=8); t_data += time.time() - td
            if so:
                Xs, Cs, Ls, Ks, Os, Ss = (np.stack([o[i] for o in so]) for i in range(6))
                idx = rng.permutation(len(Xs))
                for b in range(0, len(idx) - TR.BATCH + 1, TR.BATCH):
                    j = idx[b:b + TR.BATCH]
                    xt = torch.from_numpy(np.concatenate([Xs[j], Ss[j][..., None]], -1).astype(np.float32)).permute(0, 3, 1, 2).contiguous().to(dev)
                    ct = torch.from_numpy(Cs[j]).long().to(dev); lt = torch.from_numpy(Ls[j]).float().to(dev)
                    kt = torch.from_numpy(Ks[j].astype(np.int64)).to(dev); ot = torch.from_numpy(Os[j].astype(np.float32)).permute(0, 3, 1, 2).to(dev)
                    qm = torch.full(ct.shape, -1.0, device=dev); km = torch.ones(ct.shape, dtype=torch.bool, device=dev)
                    loss, _, _ = LS(net, xt, ct, lt, kt, ot, qm, km)
                    opt.zero_grad(); loss.backward(); opt.step()
                    if sched.last_epoch < steps: sched.step()
                    loss_sum += loss.item() * len(j); seen += len(j)
            # (a) recurrent clips
            td = time.time(); co = pool.map(_clip, citems[cb * TR.BATCH:(cb + 1) * TR.BATCH], chunksize=1); t_data += time.time() - td
            Xc, Cc, Lc, Kc, Oc, Qc, KMc, HPc, SPc = (np.stack([o[i] for o in co]) for i in range(9))
            nb = len(Xc); prior = torch.zeros(nb, 1, H, W, device=dev)
            for j in range(L_CLIP):
                if j > 0:
                    prior = warp_t(prior, torch.from_numpy(HPc[:, j]).to(dev), dev)
                    keep = torch.from_numpy((rng.random(nb) >= PDROP).astype(np.float32)).to(dev)[:, None, None, None]
                    prior = prior * keep
                prior = torch.maximum(prior, torch.from_numpy(SPc[:, j].astype(np.float32))[:, None].to(dev))
                xt = torch.cat([torch.from_numpy(Xc[:, j].astype(np.float32)).permute(0, 3, 1, 2).to(dev), prior], 1).contiguous()
                ct = torch.from_numpy(Cc[:, j]).long().to(dev); lt = torch.from_numpy(Lc[:, j]).float().to(dev)
                kt = torch.from_numpy(Kc[:, j].astype(np.int64)).to(dev); ot = torch.from_numpy(Oc[:, j].astype(np.float32)).permute(0, 3, 1, 2).to(dev)
                qm = torch.from_numpy(Qc[:, j].astype(np.float32)).to(dev); km = torch.from_numpy(KMc[:, j]).to(dev)
                loss, logits, light = LS(net, xt, ct, lt, kt, ot, qm, km)
                opt.zero_grad(); loss.backward(); opt.step()
                if sched.last_epoch < steps: sched.step()
                loss_sum += loss.item() * nb; seen += nb
                prior = cal_moving(logits.detach(), cw)[:, 1:2]
        row = dict(epoch=ep, loss=round(loss_sum / max(seen, 1), 4), minutes=round((time.time() - t0) / 60, 1), data_minutes=round(t_data / 60, 1), seen=seen,
                   prior_w=round(float(net.stem[0].weight.detach()[:, IN_CH - 1].abs().mean()), 5), old_w=round(float(net.stem[0].weight.detach()[:, :IN_CH - 1].abs().mean()), 5))
        row = run_val(row); print(json.dumps(row), flush=True)
        sd = {k: v.cpu() for k, v in net.state_dict().items()}
        torch.save(dict(state=sd, meta=meta, epoch=ep, val=row), out / 'last.pt'); torch.save(dict(state=sd, meta=meta, epoch=ep, val=row), out / f'ep{ep}.pt')
    pool.close()


if __name__ == '__main__':
    main()
