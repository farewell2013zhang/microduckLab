"""t62/draw_new62.py SET KEY DIR_T61E DIR_T62 NMAX OUTDIR: sample of frames hit by T62 but not by T61e (FRJ dumps of both, di = 1 rows),
spread over tags (round robin, every 5th new frame of a tag at most). Each picture: T61e panel | T62 panel (draw61d: title above, legend
below, magenta outline + hatch = detected, green = truth). SET yard61: KEY is ignored, frames come from env FR='tag:f,...'."""
import sys, os, glob, pickle, json, collections
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t62')
import common61b as C, numpy as np, cv2, draw61d as DR
st, key, d1, d2, nmax, od = sys.argv[1:7]; nmax = int(nmax); os.makedirs(od, exist_ok=True)
N = C.N
import lk51 as LK
if os.environ.get('FR'):
    want = [(x.split(':')[0], int(x.split(':')[1])) for x in os.environ['FR'].split(',')]
else:
    def hits(p): return {(t, f) for di, t, f, h, mv, sp, fl, osh in json.load(open(p))['rows'] if di == 1 and h}
    a = hits(f'{N}/t61e/res/sets/frj_{key}_T61e_C12_S3+S4.json'); b = hits(f'{N}/t62/res/sets/frj_{key}_T62_C12_S3+S4.json')
    new = sorted(b - a); per = collections.defaultdict(list)
    for t, f in new: per[t].append(f)
    for t in per: per[t] = per[t][::5]
    want = []; i = 0
    while len(want) < nmax and any(per.values()):
        for t in sorted(per):
            if per[t] and len(want) < nmax: want.append((t, per[t].pop(0)))
    print(key, 'new hit frames', len(new), 'tags', len(per))
def regs(d, tag, f):
    for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
        c = pickle.load(open(fn, 'rb'))
        if f in c['frames']: return [C.up(p) for oi, p in c['frames'][f]]
    return []
for tag, f in want:
    clip = C.clip_of(st, tag)
    if st == 'yard61':
        sys.path.insert(0, f'{N}/t60'); from draw60 import half
        tm = half(cv2.imread(f'{N}/t61/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED) >= 10)
    else:
        sys.path.insert(0, f'{N}/t59'); import sc59, truth59 as TR; TR.patch(C.M); S = TR.seg(tag); tm = LK.truth_half(S, clip.Z, f, C.R4)
    im = clip.img(f)
    p1 = DR.panel(im, regs(d1, tag, f), tm, [f'{tag} f{f}: newly found by T62', 'middle: T61e C12_S3+S4 (baseline)', 'right: T62 C12_S3+S4'])
    p2 = DR.panel(im, regs(d2, tag, f), tm, ['', '', ''])
    pic = np.hstack([p1, np.full((p1.shape[0], 6, 3), 255, np.uint8), p2[:, DR.PW + 4:]])
    cv2.imwrite(f'{od}/new_{key}_{tag}_{f}.jpg', pic, [cv2.IMWRITE_JPEG_QUALITY, 85]); print('wrote', tag, f)
