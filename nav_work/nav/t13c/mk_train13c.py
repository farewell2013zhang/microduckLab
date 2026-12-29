"""t13c/mk_train13c.py: builds t13c/train_t13c.py from t13b/train_t13b.py (exact-string patches, each must match once).
Adds: DEV (cpu | mps), TWIN_DIRS (colon list, every dir name containing 'twin_t13'), TWIN_PER_EPOCH (random clip subset per
epoch, 0 = all), held-out validation scenes of datagen_gen / datagen_t7t never trained (VAL_HOLD = last 6 of each, sorted),
KD_W (distillation to the INIT net's class softmax on non-twin samples = learning without forgetting), per-epoch checkpoints."""
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
s = open(f'{N}/t13b/train_t13b.py').read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:70], s.count(a)); s = s.replace(a, b)
rep('"""t13b/train_t13b.py NAME EPOCHS:', '"""t13c/train_t13c.py NAME EPOCHS: design 055 T13c - t13b/train_t13b.py + DEV, TWIN_DIRS, TWIN_PER_EPOCH, held-out\n'
    'gen/t7t val scenes (last 6 of each, never trained), KD_W distillation to INIT on non-twin samples, per-epoch checkpoints.\nT13b header: t13b/train_t13b.py NAME EPOCHS:')
s = s.replace("'twin_t13b' in", "'twin_t13' in")
rep("width = 16; dev = torch.device('cpu')   # CPU only (T7f)", "width = 16; dev = torch.device(os.environ.get('DEV', 'cpu'))")
rep("        extra += sorted((VS / d).glob('s*.npz'))\n",
    "        ex = sorted((VS / d).glob('s*.npz'))\n        extra += ex[:-6] if d.endswith(('datagen_t7t', 'datagen_t13c')) else ex\n")
rep("    gen = sorted((VS / 'data/datagen_gen').glob('s*.npz'))   # the T7n general mix: GEN_PER_EPOCH drawn per epoch\n",
    "    gen = sorted((VS / 'data/datagen_gen').glob('s*.npz'))[:-6]   # T13c: last 6 held out for validation\n")
rep("    twin = sorted((VS / os.environ.get('TWIN_DIR', 'data/twin_t13b')).glob('*.npz'))\n",
    "    twin = [p for d in os.environ.get('TWIN_DIRS', 'data/twin_t13b').split(':') for p in sorted((VS / d).glob('*.npz'))]\n"
    "    tw_n = int(os.environ.get('TWIN_PER_EPOCH', '0')) or len(twin)\n")
rep("len(twin) * twin_rep * 23 // tw_step", "min(tw_n, len(twin)) * twin_rep * 23 // tw_step")
rep("+ twin * twin_rep\n", "+ [twin[i] for i in rng.choice(len(twin), min(tw_n, len(twin)), replace=False)] * twin_rep\n")
rep("                twin_clips=len(twin),", "                twin_clips=len(twin), twin_per_epoch=tw_n, kd_w=float(os.environ.get('KD_W', '0')), max_lr=float(os.environ.get('MAX_LR', '5e-4')), twin_dirs=os.environ.get('TWIN_DIRS', 'data/twin_t13b'),")
rep("    net.load_state_dict(st)\n", "    net.load_state_dict(st)\n    kd_w = float(os.environ.get('KD_W', '0'))\n"
    "    if kd_w > 0:\n        teacher = MN.MotionNet(width, boundary=True, in_ch=in_ch).to(dev); teacher.load_state_dict(st); teacher.eval()\n"
    "        for p_ in teacher.parameters(): p_.requires_grad_(False)\n")
rep("                opt.zero_grad(); loss.backward(); opt.step()\n",
    "                if kd_w > 0:   # learning without forgetting: class softmax of INIT on non-twin samples (T = 2)\n"
    "                    simm = ~notm.flatten(1).any(1)\n"
    "                    if simm.any():\n"
    "                        with torch.no_grad(): tl = teacher(xt[simm])[0]\n"
    "                        loss = loss + kd_w * 4.0 * F.kl_div(F.log_softmax(logits[simm] / 2, 1), F.log_softmax(tl / 2, 1), log_target=True, reduction='none').sum(1).mean()\n"
    "                opt.zero_grad(); loss.backward(); opt.step()\n")
rep("logits, light, kind, own = net(torch.from_numpy(xs).permute(0, 3, 1, 2).contiguous())",
    "logits, light, kind, own = net(torch.from_numpy(xs).permute(0, 3, 1, 2).contiguous().to(dev))")
rep("        torch.save(dict(state=net.state_dict(), meta=meta, epoch=ep, val=row), out / 'last.pt')\n",
    "        sd = {k: v.cpu() for k, v in net.state_dict().items()}\n"
    "        torch.save(dict(state=sd, meta=meta, epoch=ep, val=row), out / 'last.pt'); torch.save(dict(state=sd, meta=meta, epoch=ep, val=row), out / f'ep{ep}.pt')\n")
rep("best = row['val_outline_ap']; torch.save(dict(state=net.state_dict(),", "best = row['val_outline_ap']; torch.save(dict(state={k: v.cpu() for k, v in net.state_dict().items()},")
open(f'{N}/t13c/train_t13c.py', 'w').write(s); print('ok')
