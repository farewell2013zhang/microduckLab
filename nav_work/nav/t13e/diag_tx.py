"""t13e/diag_tx.py NET TX[,TX..]: diagnostic only (no training): moving AP of NET on twinval / genval / simval when a fixed test-time
transform TX is applied to every input picture before the plain val noise. Tells which image factor carries the gap.
TX: none, dim (x0.6), gam (gamma 1.6), desat (50% to grey), wb (grey-world), blur (G 0.8), bright (x1.65 clipped),
satup (saturation x1.6), clip (x1.35 + gamma 0.8, clipped)."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c')
import train_t13c as T

def tx(a, name):
    if name == 'dim': return a * 0.6
    if name == 'gam': return 255 * (np.clip(a, 0, 255) / 255) ** 1.6
    if name == 'desat': g = (a * np.array([.299, .587, .114], np.float32)).sum(-1, keepdims=True); return 0.5 * a + 0.5 * g
    if name == 'wb': m = a.reshape(-1, 3).mean(0) + 1e-3; return a * (m.mean() / m)
    if name == 'blur': return cv2.GaussianBlur(a, (0, 0), 0.8)
    if name == 'bright': return np.clip(a * 1.65, 0, 255)
    if name == 'clip': return np.clip(255 * (np.clip(a * 1.35, 0, 255) / 255) ** 0.8, 0, 255)
    if name == 'satup':
        g = (a * np.array([.299, .587, .114], np.float32)).sum(-1, keepdims=True); return np.clip(g + 1.6 * (a - g), 0, 255)
    return a

_TX = os.environ.get('TX', 'none'); _pn = T.plain_noise
def plain_tx(rng):
    f = _pn(rng)
    return lambda a, which: f(tx(a, _TX).astype(np.float32), which)
T.plain_noise = plain_tx
if os.environ.get('FIX'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e'); import regfix
    _srf = T.scene_raw
    T.scene_raw = lambda path: regfix.fix_scene(_srf(path)) if 'twin' in str(path) else _srf(path)

if __name__ == '__main__':
    import torch, motion_net as MN, train_motion_net as TR
    from multiprocessing import Pool
    VS = T.VS; dev = torch.device('mps')
    name = sys.argv[1]
    c = torch.load(VS / f'models/motion_net/{name}/last.pt', map_location='cpu', weights_only=False)
    net = MN.MotionNet(16, boundary=True, in_ch=c['state']['stem.0.weight'].shape[1]); net.load_state_dict(c['state']); net.eval().to(dev)
    sets = {'twinval': sorted((VS / 'data/twin_t13c_val').glob('*.npz')), 'genval': sorted((VS / 'data/datagen_gen').glob('s*.npz'))[-6:],
            'simval': [p for p in sorted(TR.DATA.glob('s*.npz')) if int(p.stem[1:]) in TR.VAL_SEEDS]}
    want = sys.argv[3].split(',') if len(sys.argv) > 3 else list(sets)
    pool = Pool(3); res = {}
    for k in want:
        ps = sets[k]; rng = np.random.default_rng(1)
        items = [(str(p), f, int(rng.integers(1 << 31)), 'val') for p in ps for f in range(2, T.nframes(str(p)), 3 if 'twin' not in k else 2)]
        hp, hn = np.zeros(1000), np.zeros(1000)
        for c0 in range(0, len(items), 600):
            X, C, *_ = T.build(pool, items[c0:c0 + 600])
            with torch.no_grad():
                for b in range(0, len(X), 32):
                    lg, li, _k, _o = net(torch.from_numpy(X[b:b + 32].astype(np.float32)).permute(0, 3, 1, 2).contiguous().to(dev))
                    p, _ = TR.corrected(lg, li, c['meta']['class_weights'], c['meta']['light_pos_weight'])
                    pm = p[:, 1].cpu().numpy(); cs = C[b:b + 32]; ok = cs != T.IGNORE
                    hp += np.histogram(pm[(cs == 1) & ok], 1000, (0, 1))[0]; hn += np.histogram(pm[(cs != 1) & ok], 1000, (0, 1))[0]
        res[k] = round(TR.ap_hist(hp, hn), 4)
    print(name, _TX, 'FIX' if os.environ.get('FIX') else '', res, flush=True)
