"""t7f/draw_examples7f.py OLD NEW: frame+truth | OLD mask | NEW mask (+ NEW's epi score channel for sim) - moving red, truth green.
Twin (t7r_l_s8, t7t_l_s9): from the twin_eval rows the 3 frames where NEW gains most, the 3 where it loses most, 2 where both
miss. Sim (held, photo_old): per scene-sample the middle frame, plus the frame with the largest NEW loss vs OLD.
Out: t7f/draw/ex_*.jpg"""
import sys, os, json, numpy as np, cv2, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import motion_net as MN, train_motion_net as TR
import sim_eval7f as SE, twin_eval7f as E
OUTD = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/draw'
old, new = sys.argv[1], sys.argv[2]; paths = []


def panel(rgb, pred, truth, label):
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    if pred is not None: v[pred] = (0.4 * v[pred] + (0, 0, 153)).astype(np.uint8)
    if truth is not None:
        c, _ = cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, c, -1, (0, 255, 0), 1)
    cv2.putText(v, label, (3, 14), 0, 0.45, (255, 255, 255), 1); return v


K = np.array([[E.FPX, 0, E.CX], [0, E.FPX, E.CY], [0, 0, 1.0]])
ro, rn = MN.Runner(old), MN.Runner(new)
for tag in ('t7r_l_s8', 't7t_l_s9'):
    F, Z, pose, mv, still = E.setup(tag)
    ro_rows = {r[0]: r[1] for r in json.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7n/res/twin_{old}_{tag}.json'))['base/moving']['rows']}
    rn_rows = {r[0]: r[1] for r in json.load(open(f'{E.OUT}/twin_{new}_{tag}.json'))['base/moving']['rows']}
    ids = sorted(rn_rows); d = np.array([rn_rows[i] - ro_rows[i] for i in ids])
    picks = {ids[j]: 'gain' for j in np.argsort(-d)[:3]}
    picks.update({ids[j]: 'loss' for j in np.argsort(d)[:3] if d[j] < 0})
    both = [i for i in ids if rn_rows[i] < 0.02 and ro_rows[i] < 0.02]
    for i in both[::max(1, len(both) // 2)][:2]: picks.setdefault(i, 'bothmiss')
    for i, kind in picks.items():
        rec_o, _, mo, a, bm = E.frame_eval(ro, F, Z, pose, i, 'base', np.random.default_rng(7), K)
        rec_n, _, mn, _, _ = E.frame_eval(rn, F, Z, pose, i, 'base', np.random.default_rng(7), K)
        img = np.hstack([panel(a, None, bm, f'{tag} f{i} {kind}'), panel(a, mo, bm, f'{old} rec {rec_o:.2f}'), panel(a, mn, bm, f'{new} rec {rec_n:.2f}')])
        p = f'{OUTD}/ex_twin_{tag}_{kind}_f{i}.jpg'; cv2.imwrite(p, img); paths.append(p)
no, mo_ = SE.load_net(old); nn_, mn_ = SE.load_net(new)
up = lambda im: cv2.resize(im, (270, 480), interpolation=cv2.INTER_NEAREST); ub = lambda m: up(m.astype(np.uint8)) > 0
for dom in ('held', 'photo_old'):
    if dom in SE.SETS: ps = sorted((SE.VS / SE.SETS[dom]).glob('*.npz')); gen = SE.frames_evalset
    else: ps = [p for p in sorted((SE.VS / 'data/photo_test').glob('s*.npz')) if 9000 <= int(p.stem[1:]) < 9100]; gen = SE.frames_datagen
    rng = np.random.default_rng(3)
    for p in rng.choice(ps, min(4, len(ps)), replace=False):
        rows = []
        for x, truth, light, now in gen(p, 90, 160, True):
            if truth.sum() < 20: continue
            outs = []
            for net, meta, xx in ((no, mo_, x[:, :7]), (nn_, mn_, x)):
                with torch.no_grad(): o = net(xx)
                pr, _ = TR.corrected(o[0], o[1], np.array(meta['class_weights']), meta['light_pos_weight'])
                outs.append(pr[0].argmax(0).numpy() == 1)
            rows.append((now, truth, outs, x[0, 7].numpy(), [o[truth].mean() for o in outs]))
        if not rows: continue
        worst = int(np.argmin([r[4][1] - r[4][0] for r in rows]))
        for j, kind in ((len(rows) // 2, 'mid'), (worst, 'worst')):
            now, truth, outs, ech, rec = rows[j]
            e = cv2.applyColorMap((np.clip(ech, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            img = np.hstack([panel(up(now), None, ub(truth), f'{dom} {p.stem} {kind}'), panel(up(now), ub(outs[0]), ub(truth), f'{old} rec {rec[0]:.2f}'),
                             panel(up(now), ub(outs[1]), ub(truth), f'{new} rec {rec[1]:.2f}'), up(e)])
            q = f'{OUTD}/ex_{dom}_{p.stem}_{kind}.jpg'; cv2.imwrite(q, img); paths.append(q)
print('\n'.join(paths))
