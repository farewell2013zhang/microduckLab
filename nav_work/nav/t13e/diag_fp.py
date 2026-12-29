"""t13e/diag_fp.py NET: where are NET's moving false positives (calibrated argmax) on twinval vs t13cval/genval: by distance to the
mover (px at net size), by brightness (any channel > 245), by image half, by label class (6/0/2/3); plus a few worst frames drawn."""
import sys, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c')
import train_t13c as T
if __name__ == '__main__':
    import torch, motion_net as MN, train_motion_net as TR
    from multiprocessing import Pool
    VS = T.VS; dev = torch.device('mps'); name = sys.argv[1]
    c = torch.load(VS / f'models/motion_net/{name}/last.pt', map_location='cpu', weights_only=False)
    net = MN.MotionNet(16, boundary=True, in_ch=c['state']['stem.0.weight'].shape[1]); net.load_state_dict(c['state']); net.eval().to(dev)
    sets = {'twinval': sorted((VS / 'data/twin_t13c_val').glob('*.npz')), 't13cval': sorted((VS / 'data/datagen_t13c').glob('s*.npz'))[-6:],
            'genval': sorted((VS / 'data/datagen_gen').glob('s*.npz'))[-6:]}
    pool = Pool(3)
    for k, ps in sets.items():
        rng = np.random.default_rng(1); acc = {}; worst = []
        items = [(str(p), f, int(rng.integers(1 << 31)), 'val') for p in ps for f in range(2, T.nframes(str(p)), 2)]
        def add(key, fp, n): a = acc.setdefault(key, [0, 0]); a[0] += fp; a[1] += n
        for c0 in range(0, len(items), 600):
            it = items[c0:c0 + 600]; X, C, *_ = T.build(pool, it)
            with torch.no_grad():
                P = []
                for b in range(0, len(X), 32):
                    lg, li, _k, _o = net(torch.from_numpy(X[b:b + 32].astype(np.float32)).permute(0, 3, 1, 2).contiguous().to(dev))
                    p, _ = TR.corrected(lg, li, c['meta']['class_weights'], c['meta']['light_pos_weight']); P.append(p.argmax(1).cpu().numpy())
            P = np.concatenate(P)
            for (path, f, _s, _k), x, cl, pr in zip(it, X, C, P):
                img = (x[..., :3].astype(np.float32) * 255).astype(np.uint8); bg = (cl != 1) & (cl != 7); fp = (pr == 1) & bg
                mv = (cl == 1) | (cl == 7)
                d = cv2.distanceTransform((~mv).astype(np.uint8), cv2.DIST_L2, 3) if mv.any() else np.full(cl.shape, 999, np.float32)
                for nm, m in [('d<3', d < 3), ('d3-10', (d >= 3) & (d < 10)), ('d>=10', d >= 10)]: add('dist ' + nm, fp[m & bg].sum(), (m & bg).sum())
                br = img.max(-1) > 245
                add('bright>245', fp[br & bg].sum(), (br & bg).sum()); add('not bright', fp[~br & bg].sum(), (~br & bg).sum())
                h = cl.shape[0] // 2
                add('top half', fp[:h][bg[:h]].sum(), bg[:h].sum()); add('bottom half', fp[h:][bg[h:]].sum(), bg[h:].sum())
                for v in (0, 2, 3, 6): add(f'class {v}', fp[cl == v].sum(), (cl == v).sum())
                add('frames w/o mover', fp.sum() if not (cl == 1).any() else 0, bg.sum() if not (cl == 1).any() else 0)
                worst.append((fp.mean(), path, f, img, cl, pr))
            worst = sorted(worst, key=lambda r: -r[0])[:4]; T._SC.clear()
        print(f'== {k} ' + ' | '.join(f'{kk} {a[0]/max(a[1],1)*100:.2f}% (n{a[1]/1e3:.0f}k)' for kk, a in acc.items()))
        if k == 'twinval':
            tiles = []
            for r in worst:
                im = r[3].copy(); ov = im.copy(); ov[r[5] == 1] = (255, 0, 255); ov[r[4] == 1] = (0, 255, 0)
                tiles.append(np.hstack([im, ov])); print('  worst', r[1].split('/')[-1], r[2], f'{r[0]*100:.1f}%')
            cv2.imwrite('draw/fp_twin_worst.png', cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
