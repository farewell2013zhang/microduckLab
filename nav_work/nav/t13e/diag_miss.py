"""t13e/diag_miss.py NET: per-frame behaviour of NET on twinval vs t13cval/genval (diagnostic): for frames with a mover >= 20 px at
net size: recall (calibrated argmax moving), mover area, colour contrast to ring (Lab dE), mover inner edge share, mover image
speed (centroid shift to the frame before, px); FP pixels split by local edge strength. Prints recall per bin."""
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
        rng = np.random.default_rng(1); rows = []; fp_e = [0, 0]; n_e = [0, 0]
        items = [(str(p), f, int(rng.integers(1 << 31)), 'val') for p in ps for f in range(2, T.nframes(str(p)), 2)]
        for c0 in range(0, len(items), 600):
            it = items[c0:c0 + 600]
            X, C, *_ = T.build(pool, it)
            with torch.no_grad():
                P = []
                for b in range(0, len(X), 32):
                    lg, li, _k, _o = net(torch.from_numpy(X[b:b + 32].astype(np.float32)).permute(0, 3, 1, 2).contiguous().to(dev))
                    p, _ = TR.corrected(lg, li, c['meta']['class_weights'], c['meta']['light_pos_weight']); P.append(p.argmax(1).cpu().numpy())
            P = np.concatenate(P)
            for (path, f, _s, _k), x, cl, pr in zip(it, X, C, P):
                img = (x[..., :3].astype(np.float32) * 255).astype(np.uint8); g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)); strong = gm > 60
                bg = (cl != 1) & (cl != 7)
                for j, msk in enumerate([bg & ~strong, bg & strong]): fp_e[j] += (pr[msk] == 1).sum(); n_e[j] += msk.sum()
                mv = cl == 1
                if mv.sum() < 20: continue
                S = T._SC.get(path) or T.scene_raw(path); T._SC[path] = S
                pm = S['cls'][f - 1] == 1
                sp = np.hypot(*(np.argwhere(mv).mean(0) - np.argwhere(pm).mean(0))) if pm.sum() >= 10 else np.nan
                lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
                ring = cv2.dilate(mv.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~mv
                dE = float(np.linalg.norm(lab[mv].mean(0) - lab[ring].mean(0))) if ring.sum() > 5 else np.nan
                ie = (cv2.Canny(g, 30, 90) > 0)[cv2.erode(mv.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)].mean() if mv.sum() > 30 else np.nan
                rows.append((float((pr[mv] == 1).mean()), mv.sum(), dE, ie, sp))
            T._SC.clear()
        R = np.array(rows, float)
        print(f'== {k}: frames {len(R)} recall mean {R[:,0].mean():.3f} det(>10%) {(R[:,0]>.1).mean():.3f} | bg FP flat {fp_e[0]/max(n_e[0],1)*100:.2f}% strong-edge {fp_e[1]/max(n_e[1],1)*100:.2f}% (strong share {n_e[1]/(n_e[0]+n_e[1])*100:.1f}%)')
        for j, nm, edges in [(1, 'area', [20, 60, 150, 400, 1e9]), (2, 'dE', [0, 20, 40, 70, 1e9]), (3, 'inner_edge', [0, .02, .08, .2, 1]), (4, 'speed_px', [0, .5, 1.5, 3, 1e9])]:
            s = []
            for a, b in zip(edges[:-1], edges[1:]):
                m = (R[:, j] >= a) & (R[:, j] < b)
                s.append(f'[{a:g},{b:g}) n{m.sum()} r{R[m,0].mean():.2f}' if m.any() else f'[{a:g},{b:g}) n0')
            print(f'  {nm}: ' + ' | '.join(s))
