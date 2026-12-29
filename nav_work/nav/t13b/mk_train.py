"""t13b/mk_train.py: builds t13b/train_t13b.py from t7f/train_e7f.py (exact-string patches, each must match once)."""
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
s = open(f'{N}/t7f/train_e7f.py').read()


def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:60], s.count(a))
    s = s.replace(a, b)


rep('"""t7f/train_e7f.py NAME EPOCHS:', '"""t13b/train_t13b.py NAME EPOCHS: design 055 T13b - copy of t7f/train_e7f.py + twin clips (TWIN_DIR, default\n'
    'data/twin_t13b from t13b/conv_train.py, all clips TWIN_REP times per epoch): their class 6 = static of unknown kind (loss\n'
    '-log(1 - p_moving), weight NOT_W), 7 = ignore (also for the outline kind); light loss off on 6/7. INIT default Be7f.\n'
    'Original header: t7f/train_e7f.py NAME EPOCHS:')
rep("    kd = kd.copy(); kd[c == IGNORE] = 2\n", "    kd = kd.copy(); kd[c == IGNORE] = 255 if 'twin_t13b' in path else 2\n")
rep("    init = os.environ.get('INIT', 'Bb')", "    init = os.environ.get('INIT', 'Be7f')")
rep("    st = m0['state']; w0 = st['stem.0.weight']\n    st['stem.0.weight'] = torch.cat(",
    "    st = m0['state']; w0 = st['stem.0.weight']\n    if w0.shape[1] < in_ch: st['stem.0.weight'] = torch.cat(")
rep("    per_epoch = len(extra) + n_old + n_gen\n    steps = epochs * per_epoch * 179 // fstep // TR.BATCH\n",
    "    twin = sorted((VS / os.environ.get('TWIN_DIR', 'data/twin_t13b')).glob('*.npz'))\n"
    "    if os.environ.get('SMOKE'): twin = twin[:3]\n"
    "    twin_rep = int(os.environ.get('TWIN_REP', '1'))\n"
    "    tw_step = int(os.environ.get('TWIN_STEP', '1'))\n"
    "    per_frames = (len(extra) + n_old + n_gen) * 179 // fstep + len(twin) * twin_rep * 23 // tw_step\n"
    "    steps = epochs * per_frames // TR.BATCH\n"
    "    not_w = float(os.environ.get('NOT_W', '1.0'))\n")
rep("                train_scenes=len(old) + len(extra),", "                twin_clips=len(twin), twin_rep=twin_rep, not_w=not_w, train_scenes=len(old) + len(extra),")
rep("[gen[i] for i in rng.choice(len(gen), min(n_gen, len(gen)), replace=False)]\n        order",
    "[gen[i] for i in rng.choice(len(gen), min(n_gen, len(gen)), replace=False)] + twin * twin_rep\n        order")
rep("for f in range(1 + int(rng.integers(fstep)), nframes(str(chosen[i])), fstep)]",
    "for f in range(1 + int(rng.integers(tw_step if 'twin_t13b' in str(chosen[i]) else fstep)), nframes(str(chosen[i])), tw_step if 'twin_t13b' in str(chosen[i]) else fstep)]")
rep("""                known = (ct != IGNORE).float()
                loss = (F.cross_entropy(logits, ct, weight=cw_t, ignore_index=IGNORE)
                        + (F.binary_cross_entropy_with_logits(light[:, 0], lt, pos_weight=pw_t, reduction='none') * known).sum() / known.sum().clamp(min=1)
                        + F.cross_entropy(kind, kt, weight=wk_t) + own_loss)""",
"""                notm = ct == 6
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
                        + F.cross_entropy(kind, kt, weight=wk_t, ignore_index=255) + own_loss)""")
rep("    pw_t = torch.tensor(float(pos_weight), dtype=torch.float32, device=dev)\n",
    "    pw_t = torch.tensor(float(pos_weight), dtype=torch.float32, device=dev)\n    cw_static = float(np.mean(cw[[0, 2, 3]]))\n")
rep("    lb = np.stack([DG._half_label(l) if l.shape != (H, W) else l for l in lab])\n",
    "    lb = np.stack([(_twin_half(l) if 'twin_t13b' in str(path) else DG._half_label(l)) if l.shape != (H, W) else l for l in lab])\n")
rep("def photometric(rng):", '''def _twin_half(l):
    \"\"\"T13b twin labels (classes 1/3/6/7, no light bit) to the net's size: ignore wins, then moving, then still, else 6.\"\"\"
    b = l.reshape(l.shape[0] // 2, 2, l.shape[1] // 2, 2).transpose(0, 2, 1, 3).reshape(l.shape[0] // 2, l.shape[1] // 2, 4)
    return np.where((b == 7).any(-1), 7, np.where((b == 1).sum(-1) >= 2, 1, np.where((b == 3).sum(-1) >= 2, 3, 6))).astype(np.uint8)


def photometric(rng):''')
open(f'{N}/t13b/train_t13b.py', 'w').write(s)
print('ok')
