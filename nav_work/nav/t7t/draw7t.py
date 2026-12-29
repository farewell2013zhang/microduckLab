"""t7t/draw7t.py OLD NEW: new failures of NEW vs OLD, each picture original | OLD | NEW (moving red, truth outline green).
Twin (4 recordings, the twin_eval moving/still rows): up to 3 new misses (OLD recall >= 0.3, NEW < 0.05, largest drop) and
up to 2 new false alarms (largest NEW - OLD background FP, NEW > 0.5 %). photo_gen: the 4 scenes with the largest per-scene
recall drop, per scene the frame with the largest drop and the frame with the largest new background FP.
Out: t7t/draw/*.jpg (paths printed)."""
import sys, os, json, numpy as np, cv2, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import motion_net as MN, train_motion_net as TR
import sim_eval7t as SE, twin_eval7t as E
OUTD = os.environ.get('DRAW_OUT', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/draw'); os.makedirs(OUTD, exist_ok=True)
old, new = sys.argv[1], sys.argv[2]
RES = {old: '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/res_net', new: '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7t/res_net'}


def panel(rgb, pred, truth, label):
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    if pred is not None: v[pred] = (0.4 * v[pred] + (0, 0, 153)).astype(np.uint8)
    if truth is not None:
        c, _ = cv2.findContours(truth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, c, -1, (0, 255, 0), 1)
    cv2.putText(v, label, (3, 14), 0, 0.45, (0, 0, 0), 3); cv2.putText(v, label, (3, 14), 0, 0.45, (255, 255, 255), 1); return v


def save(name, a, mo, mn, truth, lo, ln):
    gap = np.full((a.shape[0], 4, 3), 255, np.uint8)
    img = np.hstack([panel(a, None, truth, 'original'), gap, panel(a, mo, truth, lo), gap, panel(a, mn, truth, ln)])
    p = f'{OUTD}/{name}.jpg'; cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(p, flush=True)


if 'twin' in sys.argv[3:] or len(sys.argv) == 3:
    K = np.array([[E.FPX, 0, E.CX], [0, E.FPX, E.CY], [0, 0, 1.0]])
    ro, rn = MN.Runner(old), MN.Runner(new)
    for tag in ('t7r_l_s8', 't7r_l_s9', 't7t_l_s8', 't7t_l_s9'):
        F, Z, pose, mv, still = E.setup(tag)
        jo = json.load(open(f'{RES[old]}/twin_{old}_{tag}.json')); jn = json.load(open(f'{RES[new]}/twin_{new}_{tag}.json'))
        o = {r[0]: r[1:] for k in ('base/moving', 'base/still') for r in jo[k]['rows']}
        n = {r[0]: r[1:] for k in ('base/moving', 'base/still') for r in jn[k]['rows']}
        mvset = {r[0] for r in jn['base/moving']['rows']}
        miss = sorted([i for i in mvset if o[i][0] >= 0.3 and n[i][0] < 0.05], key=lambda i: n[i][0] - o[i][0])[:3]
        fa = sorted([i for i in n if n[i][1] > 0.005 and n[i][1] > o[i][1]], key=lambda i: o[i][1] - n[i][1])[:2]
        for kind, idx in (('miss', miss), ('falsealarm', fa)):
            for i in idx:
                rng = np.random.default_rng(7)
                r0, f0, m0, a, bm = E.frame_eval(ro, F, Z, pose, i, 'base', rng, K)
                r1, f1, m1, _, _ = E.frame_eval(rn, F, Z, pose, i, 'base', rng, K)
                save(f'twin_{tag}_{kind}_f{i}', a, m0, m1, bm, f'{old} rec {r0:.2f} fp {100*f0:.1f}%', f'{new} rec {r1:.2f} fp {100*f1:.1f}%')

if 'photo' in sys.argv[3:] or len(sys.argv) == 3:
    nets = {k: SE.load_net(k) for k in (old, new)}
    po = json.load(open(f'{RES[old]}/sim_{old}.json'))['photo_gen']['per_scene']; pn = json.load(open(f'{RES[new]}/sim_{new}.json'))['photo_gen']['per_scene']
    worst = sorted([s for s in pn if pn[s] is not None and po.get(s) is not None], key=lambda s: pn[s] - po[s])[:4]
    for s in worst:
        p = SE.VS / 'data/photo_test' / f'{s}.npz'
        out = {}
        for k, (net, meta) in nets.items():
            cw, pw = np.array(meta['class_weights']), meta['light_pos_weight']
            for f, (x, truth, light, now) in enumerate(SE.frames_datagen(p, meta['w'], meta['h'], bool(meta.get('epi')))):
                if truth.sum() < 20: continue
                with torch.no_grad(): oo = net(x)
                pr, _ = TR.corrected(oo[0], oo[1], cw, pw); pred = pr[0].argmax(0).numpy() == 1
                out.setdefault(f, {})[k] = (pred, truth, now, float(pred[truth].mean()), float(pred[~truth].mean()))
        fr = [f for f in out if len(out[f]) == 2]
        fmiss = max(fr, key=lambda f: out[f][old][3] - out[f][new][3])
        ffa = max(fr, key=lambda f: out[f][new][4] - out[f][old][4])
        for kind, f in (('miss', fmiss), ('falsealarm', ffa)):
            po_, pn_ = out[f][old], out[f][new]
            big = lambda m: cv2.resize(m.astype(np.uint8), (180, 320), interpolation=cv2.INTER_NEAREST) > 0
            save(f'photo_gen_{s}_{kind}_f{f}', cv2.resize(pn_[2], (180, 320), interpolation=cv2.INTER_LINEAR), big(po_[0]), big(pn_[0]), big(po_[1]),
                 f'{old} {po_[3]:.2f}/{100*po_[4]:.1f}%', f'{new} {pn_[3]:.2f}/{100*pn_[4]:.1f}%')
