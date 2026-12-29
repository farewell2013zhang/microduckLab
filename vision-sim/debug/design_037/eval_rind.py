import sys, numpy as np, cv2
sys.path.insert(0, '.'); sys.path.insert(0, sys.argv[1])
import train_light as TL, light_edge_teacher as LT, light_edge_eval as LE, rind
SP = sys.argv[1]
keys = np.load(f'{SP}/intrinsic_albedo_v2.npz')['keys']
LT.SIDE = 1.5
clips = {}; S = {'I/(I+R+D)': [], '(I+N)/(all)': [], 'I alone': []}; K = []; cache = {}
for key in keys:
    path, t = key.rsplit(':', 1); t = int(t)
    if path not in clips: clips[path] = LE.prepare(path)
    c = clips[path]; img = c['img'][t]; h, w = img.shape[:2]
    full = np.load(path)['noisy'][t]
    m = rind.maps(full)
    sm = {k: cv2.resize(cv2.dilate(v, np.ones((3, 3))), (w, h), interpolation=cv2.INTER_AREA) for k, v in m.items()}
    cache[key] = sm
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ys, xs, n = LT.edges(gray, max(LT.noise_sigma(gray), 0.5))
    g = {k: LT.sample(v.astype(np.float32), xs.astype(np.float64), ys.astype(np.float64)).ravel() for k, v in sm.items()}
    e = 1e-6
    S['I/(I+R+D)'].append(g['I'] / (g['I'] + g['R'] + g['D'] + e))
    S['(I+N)/(all)'].append((g['I'] + g['N']) / (g['I'] + g['N'] + g['R'] + g['D'] + e))
    S['I alone'].append(g['I'])
    K.append(LE.kinds(c, t, ys, xs, n))
np.savez_compressed(f'{SP}/rind_v2_maps.npz', keys=np.array(list(cache)), **{f'{k}_{i}': v[k] for i, v in enumerate(cache.values()) for k in v})
k = {name: np.concatenate([d[name] for d in K]) for name in K[0]}
for name, s in S.items():
    print(f'== RINDNet {name}  (AUC: light kind row scored more light than boundary kind column)')
    print(LE.table(np.concatenate(s), k))
