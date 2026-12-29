"""t7f/draw_long.py SET N: frames where the long-baseline score has the most background above its 1 % threshold:
now | g1 score | long score | past frame; green = mover now, yellow = mover in the past frame (photo_old only). Out: t7f/draw/"""
import sys, json, os, numpy as np, cv2
src = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/epi_eval2.py').read().split("if __name__")[0]
exec(src)
set_name, ne = sys.argv[1], int(sys.argv[2])
DR = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7f/draw'
d = np.load(f'{OUT}/{set_name}_sensor.npz'); js = json.load(open(f'{OUT}/{set_name}_sensor.json'))['meta']
zk, z1, lab, fr = d['zk'].astype(np.float32), d['z'].astype(np.float32), d['lab'], d['fr']
thk = np.quantile(zk[lab == 0], 0.99); th1 = np.quantile(z1[lab == 0], 0.99)
efp = np.array([(zk[(fr == i) & (lab == 0)] > thk).mean() for i in range(len(js))])
pick = {js[i]['name'] for i in np.argsort(-efp)[:ne]}
gen = {'held': gen_held, 'photo_old': gen_photo}.get(set_name)
it = gen('sensor') if gen else gen_twin(set_name, 'sensor')
S = 3; up = lambda a, ip=cv2.INTER_NEAREST: cv2.resize(a, (W * S, H * S), interpolation=ip)
for name, now, prev, R, t, n, dd, K, frac, ign, light, lp in it:
    if name not in pick: continue
    past, Rk, tk, nk, hk, kk = lp[:6]
    a, _ = epi_evidence(now, prev, R, t, K, n, dd); b, _ = epi_evidence(now, past, Rk, tk, K, nk, hk, levels=3)
    cnt, _ = cv2.findContours(up((frac > 0.5).astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cpast = []
    if set_name == 'photo_old':
        sc, f = name.split('/'); zz = np.load(f'{VS}/data/photo_test/{sc}.npz')
        mp = cv2.resize((((zz['label'][int(f) - kk] & 7) == 1)).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.5
        cpast, _ = cv2.findContours(up(mp.astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    def hm(z, th):
        h = np.zeros((H, W, 3), np.uint8); h[..., 2] = (255 * np.clip(z / (2 * th), 0, 1)).astype(np.uint8); h = up(h)
        cv2.drawContours(h, cnt, -1, (0, 255, 0), 1); cv2.drawContours(h, cpast, -1, (0, 255, 255), 1); return h
    o = up(now, cv2.INTER_LINEAR)[..., ::-1].copy(); pp = up(past, cv2.INTER_LINEAR)[..., ::-1].copy()
    im = np.hstack([o, hm(a, th1), hm(b, thk), pp])
    cv2.putText(im, f'{name} k={kk} |tk|={100 * np.linalg.norm(tk):.1f}cm |t1|={1000 * np.linalg.norm(t):.1f}mm', (4, 14), 0, 0.4, (255, 255, 255), 1)
    fn = f"{DR}/longfp_{set_name}_{name.replace('/', '_')}.png"; cv2.imwrite(fn, im); print(fn)
