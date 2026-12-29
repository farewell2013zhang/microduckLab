"""t13e/diag_rot.py NET [SHIFT]: per-frame background FP of NET vs the camera's rotation per frame (from rel) on twinval / t13cval /
genval. SHIFT (diagnostic, twin only): use the step of frame f+SHIFT as the step into f (tests a pose-vs-picture time offset)."""
import sys, os, numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c')
import train_t13c as T
SH = int(os.environ.get('SHIFT', '0'))
if os.environ.get('FIX'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e'); import regfix
    _srf = T.scene_raw
    T.scene_raw = lambda path: regfix.fix_scene(_srf(path)) if 'twin' in str(path) else _srf(path)
    SH = 99
KS, RA, HF = float(os.environ.get('KS', '1')), float(os.environ.get('RA', '1')), float(os.environ.get('HALF', '0'))
import cv2
if KS != 1 or RA != 1 or HF:
    _sr0 = T.scene_raw
    def sr0(path):
        S = _sr0(path)
        if 'twin' in str(path):
            S['K'] = S['K'].copy(); S['K'][0, 0] *= KS; S['K'][1, 1] *= KS
            w = np.array([cv2.Rodrigues(r)[0][:, 0] for r in S['rel']])
            if HF:
                nb = np.roll(w, -1 if HF > 0 else 1, 0); w = (1 - abs(HF)) * w + abs(HF) * nb
            S['rel'] = np.array([cv2.Rodrigues(RA * v)[0] for v in w])
        return S
    T.scene_raw = sr0
    SH = SH or 99
if SH and SH != 99:
    _sr = T.scene_raw
    def sr(path):
        S = _sr(path)
        if 'twin' in str(path):
            for k in ('rel', 'step', 'normal', 'height'):
                a = S[k].copy(); a[1:] = np.roll(S[k], -SH, 0)[1:] if SH > 0 else np.roll(S[k], -SH, 0)[1:]; S[k] = a
        return S
    T.scene_raw = sr
if __name__ == '__main__':
    import torch, motion_net as MN, train_motion_net as TR
    from multiprocessing import Pool
    VS = T.VS; dev = torch.device('mps'); name = sys.argv[1]
    c = torch.load(VS / f'models/motion_net/{name}/last.pt', map_location='cpu', weights_only=False)
    net = MN.MotionNet(16, boundary=True, in_ch=c['state']['stem.0.weight'].shape[1]); net.load_state_dict(c['state']); net.eval().to(dev)
    sets = {'twinval': sorted((VS / 'data/twin_t13c_val').glob('*.npz')), 't13cval': sorted((VS / 'data/datagen_t13c').glob('s*.npz'))[-6:],
            'genval': sorted((VS / 'data/datagen_gen').glob('s*.npz'))[-6:]}
    if SH: sets = {'twinval': sets['twinval']}
    pool = Pool(3)
    for k, ps in sets.items():
        rng = np.random.default_rng(1); rows = []
        items = [(str(p), f, int(rng.integers(1 << 31)), 'val') for p in ps for f in range(2, T.nframes(str(p)), 2)]
        for c0 in range(0, len(items), 600):
            it = items[c0:c0 + 600]; X, C, *_ = T.build(pool, it)
            with torch.no_grad():
                P = []
                for b in range(0, len(X), 32):
                    lg, li, _k, _o = net(torch.from_numpy(X[b:b + 32].astype(np.float32)).permute(0, 3, 1, 2).contiguous().to(dev))
                    p, _ = TR.corrected(lg, li, c['meta']['class_weights'], c['meta']['light_pos_weight']); P.append(p.argmax(1).cpu().numpy())
            P = np.concatenate(P)
            for (path, f, _s, _k), cl, pr in zip(it, C, P):
                S = T._SC.get(path) or T.scene_raw(path); T._SC[path] = S
                R = S['rel'][f]; ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
                bg = (cl != 1) & (cl != 7) & (cl != 3)
                back = [(S['rel'][j], S['step'][j]) for j in range(f, 0, -1)]; kk, _Rk, tk = T.EC.long_pair(back)
                rows.append((ang, np.linalg.norm(S['step'][f]) * 100, (pr[bg] == 1).mean() if bg.any() else np.nan, np.linalg.norm(tk) * 100, kk))
            T._SC.clear()
        R = np.array(rows)
        s = []
        for a, b in [(0, .5), (.5, 1.5), (1.5, 3), (3, 6), (6, 99)]:
            m = (R[:, 0] >= a) & (R[:, 0] < b); s.append(f'rot[{a},{b})deg n{m.sum()} fp{np.nanmean(R[m,2])*100:.1f}% p90 {np.nanpercentile(R[m,2],90)*100 if m.any() else 0:.1f}' if m.any() else f'[{a},{b}) n0')
        t2 = []
        for ra_, rb_ in [(0, 1.5), (1.5, 99)]:
            for la, lb_ in [(0, 1), (1, 3), (3, 99)]:
                m = (R[:, 0] >= ra_) & (R[:, 0] < rb_) & (R[:, 3] >= la) & (R[:, 3] < lb_)
                t2.append(f'rot{ra_}-{rb_} base{la}-{lb_}cm n{m.sum()} fp{np.nanmean(R[m,2])*100 if m.any() else 0:.1f}')
        print('   ' + ' | '.join(t2))
        print(f'== {k} SHIFT{SH} KS{KS} RA{RA} HALF{HF} fp {np.nanmean(R[:,2])*100:.2f}% step cm med {np.median(R[:,1]):.2f} | ' + ' | '.join(s), flush=True)
