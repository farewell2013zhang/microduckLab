"""t13e/val_13e.py (copy of t13c/val_13c.py, out t13e/res) NET[:CKPT] [NET ...]: design 055 T13c VALIDATION (selection only; no eval recordings): moving AP (calibrated p_moving,
moving class vs everything else, ignore excluded) on sim val (datagen seeds 1140-1149), gen-val / t7t-val (last 6 scenes of
datagen_gen / datagen_t7t, never trained by T13c), twin-val (clips of TWIN_VAL dirs, default data/twin_t13c_val: whole training
seeds kept out). Every 3rd frame, fixed noise (plain_noise, rng per item). Out: t13c/res/val_NET.json + one line."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13c')
import train_t13c as T
import motion_net as MN, train_motion_net as TR
from multiprocessing import Pool
VS = T.VS; OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13e/res'
SETS = {'simval': [p for p in sorted(TR.DATA.glob('s*.npz')) if int(p.stem[1:]) in TR.VAL_SEEDS],
        'genval': sorted((VS / 'data/datagen_gen').glob('s*.npz'))[-6:], 't13cval': sorted((VS / 'data/datagen_t13c').glob('s*.npz'))[-6:], 't7tval': sorted((VS / 'data/datagen_t7t').glob('s*.npz'))[-6:],
        'twinval': [p for d in os.environ.get('TWIN_VAL', 'data/twin_t13c_val').split(':') for p in sorted((VS / d).glob('*.npz'))]}


def load(spec):
    name, _, ck = spec.partition(':')
    c = torch.load(VS / f'models/motion_net/{name}/{ck or "last"}.pt', map_location='cpu', weights_only=False)
    net = MN.MotionNet(16, boundary=True, in_ch=c['state']['stem.0.weight'].shape[1]); net.load_state_dict(c['state']); net.eval()
    return net, c['meta'], c['state']


if __name__ == '__main__':
    dev = torch.device(os.environ.get('DEV', 'mps'))
    pool = Pool(int(os.environ.get('POOL', '3')))
    nets = [(s,) + load(s) for s in sys.argv[1:]]
    bias = {s: float(os.environ.get('BIAS', '0')) for s in sys.argv[1:]}
    res = {s: {} for s in sys.argv[1:]}
    for k, ps in SETS.items():
        if not ps: continue
        rng = np.random.default_rng(1)
        items = [(str(p), f, int(rng.integers(1 << 31)), 'val') for p in ps for f in range(2, T.nframes(str(p)), 3 if 'twin' not in k else 2)]
        H = {s: [np.zeros(1000), np.zeros(1000)] for s, *_ in nets}
        for c0 in range(0, len(items), 600):
            X, C, L, KD, _ = T.build(pool, items[c0:c0 + 600])
            for s, net, meta, _st in nets:
                net.to(dev)
                with torch.no_grad():
                    for b in range(0, len(X), 32):
                        lg, li, _k, _o = net(torch.from_numpy(X[b:b + 32].astype(np.float32)).permute(0, 3, 1, 2).contiguous().to(dev))
                        p, _ = TR.corrected(lg, li, meta['class_weights'], meta['light_pos_weight'])
                        pm = p[:, 1].cpu().numpy(); cs = C[b:b + 32]; ok = cs != T.IGNORE
                        H[s][0] += np.histogram(pm[(cs == 1) & ok], 1000, (0, 1))[0]; H[s][1] += np.histogram(pm[(cs != 1) & ok], 1000, (0, 1))[0]
        for s in H: res[s][k] = round(TR.ap_hist(*H[s]), 4)
    for s in res:
        json.dump(res[s], open(f'{OUT}/val_{s.replace(":", "_")}.json', 'w')); print(s, res[s], flush=True)
