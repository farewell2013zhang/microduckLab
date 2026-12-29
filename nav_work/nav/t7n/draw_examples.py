"""t7n/draw_examples.py OLD NEW: frame | OLD net mask | NEW net mask (moving = red, truth mover outline = green) for a few
frames per domain: twin t7r_l_s8 / t7t_l_s9 (fixed moving sample), sim held (held039bTF), photo_old, photo_gen.
Out: t7n/draw/DOMAIN_*.jpg (net size upscaled x3 for sim, full size for the twin)."""
import sys, os, numpy as np, cv2, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7n'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import motion_net as MN, train_motion_net as TR
import sim_eval as SE
from pathlib import Path
OUTD = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7n/draw'; os.makedirs(OUTD, exist_ok=True)
old, new = sys.argv[1], sys.argv[2]
paths = []


def outline(img, m, col):
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, c, -1, col, 1)


def panel(rgb, pred, truth, label):
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    if pred is not None:
        v[pred] = (0.4 * v[pred] + (0, 0, 153)).astype(np.uint8)
    if truth is not None:
        outline(v, truth, (0, 255, 0))
    cv2.putText(v, label, (3, 14), 0, 0.45, (255, 255, 255), 1)
    return v


# twin
import twin_eval as E
from truth import box_mask
K = np.array([[E.FPX, 0, E.CX], [0, E.FPX, E.CY], [0, 0, 1.0]])
ro, rn = MN.Runner(old), MN.Runner(new)
for tag in ('t7r_l_s8', 't7t_l_s9'):
    F, Z, pose, mv, still = E.setup(tag)
    for i in mv[::50][:4]:
        rng = np.random.default_rng(7)
        rec_o, _, mo, a, bm = E.frame_eval(ro, F, Z, pose, i, 'base', rng, K)
        rec_n, _, mn, _, _ = E.frame_eval(rn, F, Z, pose, i, 'base', rng, K)
        img = np.hstack([panel(a, None, bm, f'{tag} f{i}'), panel(a, mo, bm, f'{old} rec {rec_o:.2f}'), panel(a, mn, bm, f'{new} rec {rec_n:.2f}')])
        p = f'{OUTD}/twin_{tag}_f{i}.jpg'; cv2.imwrite(p, img); paths.append(p)
# sim
no, mo_ = SE.load_net(old); nn_, mn_ = SE.load_net(new)
for dom, picks in (('held', 4), ('photo_old', 4), ('photo_gen', 4)):
    if dom in SE.SETS:
        ps = sorted((SE.VS / SE.SETS[dom]).glob('*.npz')); gen = SE.frames_evalset
    else:
        lo = 9000 if dom == 'photo_old' else 9100
        ps = [p for p in sorted((SE.VS / 'data/photo_test').glob('s*.npz')) if lo <= int(p.stem[1:]) < lo + 100]; gen = SE.frames_datagen
    rng = np.random.default_rng(3)
    for p in rng.choice(ps, min(picks, len(ps)), replace=False):
        fr = [x for x in gen(p, 90, 160) if x[1].sum() >= 20]
        if not fr: continue
        x, truth, light, now = fr[len(fr) // 2]
        outs = []
        for net, meta in ((no, mo_), (nn_, mn_)):
            with torch.no_grad(): o = net(x)
            pr, _ = TR.corrected(o[0], o[1], np.array(meta['class_weights']), meta['light_pos_weight'])
            outs.append(pr[0].argmax(0).numpy() == 1)
        up = lambda im: cv2.resize(im, (270, 480), interpolation=cv2.INTER_NEAREST)
        ub = lambda m: up(m.astype(np.uint8)) > 0
        rec = [o[truth].mean() for o in outs]
        img = np.hstack([panel(up(now), None, ub(truth), f'{dom} {p.stem}'), panel(up(now), ub(outs[0]), ub(truth), f'{old} rec {rec[0]:.2f}'),
                         panel(up(now), ub(outs[1]), ub(truth), f'{new} rec {rec[1]:.2f}')])
        q = f'{OUTD}/{dom}_{p.stem}.jpg'; cv2.imwrite(q, img); paths.append(q)
print('\n'.join(paths))
