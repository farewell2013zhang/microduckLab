"""t7e/draw.py SET MODE N_EACH: examples original | truth outline | epi score*confidence | Bb moving (argmax), 3x upscaled.
Picks per SET: frames where Bb misses (recall < 2 %) with the most epi mover recall at the set's 1 % FP threshold,
frames where epi is worst (most background above threshold), and random. Out: t7e/draw/SET_MODE_kind_NAME.png"""
import sys, json, os, numpy as np, cv2
sys.argv += [] ; sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7e')
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t7e/epi_eval.py').read().split("if __name__")[0]
exec(src)
set_name, mode, ne = sys.argv[1], sys.argv[2], int(sys.argv[3])
DR = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7e/draw'; os.makedirs(DR, exist_ok=True)
d = np.load(f'{OUT}/{set_name}_{mode}.npz'); js = json.load(open(f'{OUT}/{set_name}_{mode}.json'))['meta']
z, lab, fr = d['z'].astype(np.float32), d['lab'], d['fr']
th = np.quantile(z[lab == 0], 0.99)
nf = len(js)
er = np.array([(z[(fr == i) & (lab > 0)] > th).mean() for i in range(nf)])
efp = np.array([(z[(fr == i) & (lab == 0)] > th).mean() for i in range(nf)])
bbr = np.array([m['bb_rec'] for m in js])
pick = {}
miss = np.nonzero(bbr < 0.02)[0]
for i in miss[np.argsort(-er[miss])][:ne]: pick[js[i]['name']] = 'bbmiss'
for i in np.argsort(-efp)[:ne]: pick.setdefault(js[i]['name'], 'epifp')
for i in np.argsort(er + (bbr >= 0.02))[:ne]: pick.setdefault(js[i]['name'], 'epimiss')
print('threshold z', th, 'picked', pick)
gen = {'held': gen_held, 'photo_old': gen_photo}.get(set_name)
it = gen(mode) if gen else gen_twin(set_name, mode)
bb = Bb()
for name, now, prev, R, t, n, dd, K, frac, ign, light in it:
    if name not in pick: continue
    lb = labels_from_frac(frac, ign)
    zz, c = epi_evidence(now, prev, R, t, K, n, dd)
    p, dec = bb(now, prev, R, t, n, dd, K)
    S = 3; up = lambda a, it=cv2.INTER_NEAREST: cv2.resize(a, (W * S, H * S), interpolation=it)
    o = up(now, cv2.INTER_LINEAR)[..., ::-1].copy()
    tr = o.copy(); cnt, _ = cv2.findContours(up((lb > 0).astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(tr, cnt, -1, (0, 255, 0), 1)
    # score (red, saturating at 2x the 1 % threshold) where confident; unknown (conf <= 2) dark blue
    s = np.clip(zz / (2 * th), 0, 1); unk = c <= 2
    hm = np.zeros((H, W, 3), np.uint8); hm[..., 2] = (255 * s).astype(np.uint8); hm[..., 1] = (255 * (zz > th)).astype(np.uint8) // 3
    hm[unk] = (60, 20, 20)
    hm = up(hm); cv2.drawContours(hm, cnt, -1, (0, 255, 0), 1)
    bm = (o * 0.4).astype(np.uint8); bm[up(dec.astype(np.uint8)) > 0] = (255, 0, 255); cv2.drawContours(bm, cnt, -1, (0, 255, 0), 1)
    im = np.hstack([o, tr, hm, bm])
    cl = ['walk', 'turn', 'quiet'][cam_class(R, t)]
    cv2.putText(im, f'{set_name} {mode} {name} {cl} |t|={1000 * np.linalg.norm(t):.1f}mm', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    fn = f"{DR}/{set_name}_{mode}_{pick[name]}_{name.replace('/', '_')}.png"; cv2.imwrite(fn, im); print(fn)
