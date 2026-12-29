import sys, numpy as np, cv2
sys.path.insert(0, '.')
import light_edge_teacher as LT, light_edge_eval as LE
SP = sys.argv[1]; keys = np.load(f'{SP}/intrinsic_albedo_v2.npz')['keys']; LT.SIDE = 1.5
z = np.load(f'{SP}/rind_v2_maps.npz'); rk = list(z['keys'])
clips = {}; S = {'chroma rule': [], 'RINDNet (I+N)/all': [], 'both (mean rank)': []}; K = []
def rank(a): return np.argsort(np.argsort(a)) / max(len(a) - 1, 1)
for key in keys:
    path, t = key.rsplit(':', 1); t = int(t)
    if path not in clips: clips[path] = LE.prepare(path)
    c = clips[path]; img = c['img'][t]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ys, xs, n = LT.edges(gray, max(LT.noise_sigma(gray), 0.5))
    f = cv2.GaussianBlur(img.astype(np.float32), (3, 3), 0.7) + 1.0
    s = f.sum(-1, keepdims=True); logI = np.log(s[..., 0]); chrom = f / s
    side = lambda a, k: LT.sample(a.astype(np.float32), xs + k * LT.SIDE * n[:, 0], ys + k * LT.SIDE * n[:, 1])
    dI = np.abs(side(logI, 1) - side(logI, -1)).ravel()
    dC = np.abs(side(chrom, 1) - side(chrom, -1)).sum(1) / np.maximum(side(chrom, 1) + side(chrom, -1), 1e-3).mean(1) * 0.5  # relative chroma change
    light = dI / (dI + dC + 1e-6)
    i = rk.index(key); g = {k: LT.sample(z[f'{k}_{i}'].astype(np.float32), xs.astype(np.float64), ys.astype(np.float64)).ravel() for k in 'RIND'}
    rl = (g['I'] + g['N']) / (g['I'] + g['N'] + g['R'] + g['D'] + 1e-6)
    S['chroma rule'].append(light); S['RINDNet (I+N)/all'].append(rl); S['both (mean rank)'].append(0.5 * (rank(light) + rank(rl)))
    K.append(LE.kinds(c, t, ys, xs, n))
k = {name: np.concatenate([d[name] for d in K]) for name in K[0]}
for name, s in S.items():
    print(f'== {name}'); print(LE.table(np.concatenate(s), k))
