"""diag46/draw46.py: ~10 typical failures -> draw/. Left: original at window start; right: frame at +0.5 s with truth mask outline
start (green) / end (red), measured region start (cyan) / end (yellow), true own-motion arrow (magenta), numbers. Half size."""
import sys, json, collections, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/diag46')
import render44 as R4
import importlib.util
spec = importlib.util.spec_from_file_location('s46', f'{N}/diag46/sum46.py')
D = f'{N}/diag46'; TAGS = ['t42v_l_s217', 't42v_l_s218', 't42v_l_s233']
rows = [l.rstrip('\n').split('\t') for l in open(f'{D}/res/win46.tsv')]; H = rows[0]; rows = [dict(zip(H, r)) for r in rows[1:]]
REC = {}
for t in TAGS:
    for l in open(f'{D}/out/{t}.d46.jsonl'):
        r = json.loads(l); REC[(t[-4:], r['ci'])] = r
pick = []; per = collections.defaultdict(list)
for r in rows:
    if r['class']: per[r['class']].append(r)
quota = max(1, 12 // max(len(per), 1))
for k, v in sorted(per.items(), key=lambda x: -len(x[1])):
    pick += v[:quota + (1 if len(v) > 10 else 0)]
pick = pick[:12]
SEG = {}
def unpack(z):
    k, b, sh = z; return k, np.unpackbits(np.array(b, np.uint8))[:sh[0] * sh[1]].reshape(sh).astype(bool)
def outline(img, m, col, s):
    if m is None or not m.any(): return
    mm = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, col, 1)
for r in pick:
    t = f't42v_l_{r["seed"]}'; rec = REC[(r['seed'], int(r['ci']))]
    if t not in SEG: SEG[t] = dict(np.load(f'{N}/seg44/seg/{t}.seg44.npz'))
    S = SEG[t]; ks, zs = unpack(rec['zst']['s']); ke, ze = unpack(rec['zst']['e5'])
    im0 = cv2.imread(f'{N}/t34/runs/{t}_frames/{ks:06d}.jpg'); im1 = cv2.imread(f'{N}/t34/runs/{t}_frames/{ke:06d}.jpg')
    a = cv2.resize(im0, (180, 320), interpolation=cv2.INTER_AREA); b = cv2.resize(im1, (180, 320), interpolation=cv2.INTER_AREA)
    m0 = R4.mask_of(S, ks) if S['npx'][ks] > 0 else None; m1 = R4.mask_of(S, ke) if S['npx'][ke] > 0 else None
    outline(b, m0, (0, 200, 0), 0.5); outline(b, m1, (0, 0, 255), 0.5); outline(b, zs, (255, 255, 0), 0.5); outline(b, ze, (0, 255, 255), 0.5)
    cv2.circle(a, (int(rec['u'] / 2), int(rec['v'] / 2)), 4, (0, 255, 255), 1)
    if rec['kind'] == 'synT' and m0 is not None and m0.any():
        c0 = np.argwhere(m0).mean(0)[::-1] / 2; ou = np.array(rec['tgt']['W5']['own_uv']) / 2
        cv2.arrowedLine(b, tuple(int(x) for x in c0), tuple(int(x) for x in c0 + ou), (255, 0, 255), 1, tipLength=0.2)
    pan = np.concatenate([a, np.full((320, 4, 3), 255, np.uint8), b], 1)
    pan = np.concatenate([pan, np.zeros((92, pan.shape[1], 3), np.uint8)], 0)
    txt = [f'{r["seed"]} c{r["ci"]} {r["kind"]} {r["comb"]} [{r["class"]}]',
           f'cam {r["dC_mm"]}mm (head frozen {r["dCheadfrozen_mm"]}) rot {r["dR_deg"]}deg fr {r["nallow"]}/{r["nf"]}',
           f'own {r["own_px"]}px zoom {r["zoom_px"]} par {r["par_px"]} cos|fake {r["cosep|fake"]} z {r["depth"]}m',
           f'meas At {r["At"]} thr {r["thr"]} se {r["se"]} rho {r["rho"]} {r["why|path"]}',
           f'ORA {r["ora"]} At {r["ora_At"]} ov {r["ov"]} vis {r["vis"]}']
    for i, s in enumerate(txt): cv2.putText(pan, s, (3, 334 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
    import re; cl = re.sub(r'[^A-Za-z0-9]+', '-', r['class']).strip('-')
    cv2.imwrite(f'{D}/draw/{r["kind"]}_{cl}_{r["seed"]}_c{r["ci"]}.jpg', pan, [cv2.IMWRITE_JPEG_QUALITY, 85])
print('drew', len(pick), 'classes', {k: len(v) for k, v in per.items()})
