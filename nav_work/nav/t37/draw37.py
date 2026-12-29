"""t37/draw37.py img | vid: T37 pictures of the longest wrong segment of each big primary class (middle frame) and H.264 clips of the 3 longest
wrong segments (segment -2 s .. +2 s). Layout as t36/vid36.py: left original, right: green = truth target outline, magenta = raw net moving
mask (latest net frame), red box/dot = c3m3 lock; bottom bar: class, route, start, visibility, surface, chain length, turn rate."""
import sys, os, json, glob, subprocess, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t37'
for p in ('t7', 'g7', 't19/truth'): sys.path.insert(0, f'{N}/{p}')
from load import load
from truth19 import truth_v19
VR = ['visible', 'behind camera', 'out of view', 'occluded', 'cannot-tell']; SURF = ['none', 'floor', 'wall', 'furniture', 'prop', 'mirror']
SEG = json.load(open(f'{O}/res/seg37.json'))
CACHE = {}


def ctx(tag):
    if tag not in CACHE:
        D = {}
        for fp in sorted(glob.glob(f'{N}/t19/cache_real/{tag}.c*.npz')):
            z = np.load(fp)
            for k in z.files:
                if k.startswith('i_'): D[int(z[k])] = (fp, k[2:])
        CACHE.clear()
        CACHE[tag] = dict(G=load(tag, f'{N}/t9/runs')['F'], rows=[json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_c3c.jsonl')],
                          Z={k: v for k, v in np.load(f'{N}/t19/truth/{tag}.truth19.npz').items()}, D=D, fr=np.load(f'{O}/res/fr37_{tag}.npz'), zc={})
    return CACHE[tag]


def frame(tag, i, cls, seg):
    c = ctx(tag); G, rows, Z, D, fr = c['G'], c['rows'], c['Z'], c['D'], c['fr']
    bgr = cv2.imread(G['path'][i]); res = bgr.copy(); h, w = bgr.shape[:2]
    ni = max([k for k in range(i - 2, i + 1) if k in D], default=None)
    if ni is not None:
        fp, kk = D[ni]
        if fp not in c['zc']: c['zc'].clear(); c['zc'][fp] = np.load(fp)
        m = np.unpackbits(c['zc'][fp]['mask_' + kk])[:h * w].reshape(h, w).astype(bool); res[m] = (0.5 * res[m] + [127, 0, 127]).astype(np.uint8)
    tm = truth_v19(bgr, Z, i)[0]; cn, _ = cv2.findContours(tm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(res, cn, -1, (0, 255, 0), 2)
    r = rows[i]
    if r['st'] == 'track' and r.get('u') is not None:
        if r.get('bb'): cv2.rectangle(res, tuple(r['bb'][:2]), tuple(r['bb'][2:]), (0, 0, 255), 2)
        cv2.circle(res, (int(r['u']), int(r['v'])), 6, (0, 0, 255), -1)
    on = bool(fr['on'][i]); trk = bool(fr['trk'][i])
    lk = 'LOCK ON TARGET' if on else ('LOCK ON WRONG THING' if trk else 'NO LOCK')
    im = np.hstack([bgr, res]); bar = np.zeros((78, im.shape[1], 3), np.uint8)
    l1 = f"{tag} f{i} {lk} | target {VR[int(fr['vr'][i])]} {Z['speed'][i]:.2f} m/s"
    l2 = (f"seg {seg['s']}-{seg['e']} class {cls} | route {fr['kind'][i]} | {seg['start']} | surface {SURF[int(fr['surf'][i])]}{'+edge' if fr['edge'][i] else ''}"
          f" | chain {int(fr['chl'][i])} | turn {fr['rate'][i]:.0f} d/s{' | HOLD' if fr['hold'][i] else ''}")
    cv2.putText(bar, l1, (6, 24), 0, 0.55, (255, 255, 255), 1); cv2.putText(bar, l2, (6, 52), 0, 0.45, (255, 255, 255), 1)
    return np.vstack([im, bar])


if sys.argv[1] == 'img':
    done = []
    for cls in ('object', 'hold', 'near', 'floor', 'longchain', 'wall', 'floor_e'):
        s = next(s for s in SEG if s['cls'] == cls and s['tag'] + str(s['s']) not in done); done.append(s['tag'] + str(s['s']))
        i = (s['s'] + s['e']) // 2; c = ctx(s['tag'])
        # prefer a frame of the segment whose own class equals the segment class, nearest the middle
        p = f"{O}/draw/{cls}_{s['tag']}_f{i}.png"; cv2.imwrite(p, frame(s['tag'], i, cls, s)); print(p, s['n'], s['start'], s['kind'], f"vis {s['vis']:.2f}")
else:
    fr_dir = f'{O}/vid/tmp'; os.makedirs(fr_dir, exist_ok=True)
    for s in SEG[:3]:
        a, b = max(0, s['s'] - 30), s['e'] + 30
        for fn in glob.glob(f'{fr_dir}/*.png'): os.remove(fn)
        for j, i in enumerate(range(a, b)): cv2.imwrite(f'{fr_dir}/{j:05d}.png', frame(s['tag'], i, s['cls'], s))
        p = f"{O}/vid/w37_{s['tag']}_f{s['s']}-{s['e']}.mp4"; assert not os.path.exists(p), p
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '15', '-i', f'{fr_dir}/%05d.png', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', p], check=True)
        print(p, s['n'], s['cls'], s['start'], s['kind'])
    for fn in glob.glob(f'{fr_dir}/*.png'): os.remove(fn)
    os.rmdir(fr_dir)
