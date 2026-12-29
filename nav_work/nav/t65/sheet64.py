"""t64/sheet64.py SET TAG A B STEP DIR OUT [COLS]: contact sheet of frames A..B (every STEP) of DIR (T64 output chunk dir): truth green,
confirmed (input) regions magenta, HELD regions (id >= 100000) cyan; frame number top-left, 'H' if a held region is drawn. Downscaled."""
import sys, glob, pickle
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t65')
import common61b as C, numpy as np, cv2
st, tag, a, b, step, d, out = sys.argv[1:8]; a, b, step = int(a), int(b), int(step); cols = int(sys.argv[8]) if len(sys.argv) > 8 else 8
import lk51 as LK
clip = C.clip_of(st, tag)
if st == 'yard61':
    sys.path.insert(0, f'{C.N}/t60'); from draw60 import half
    truth = lambda f: half(cv2.imread(f'{C.N}/t61/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED) >= 10)
else:
    sys.path.insert(0, f'{C.N}/t59'); import sc59, truth59 as TR; TR.patch(C.M); S = TR.seg(tag)
    truth = lambda f: LK.truth_half(S, clip.Z, f, C.R4)
R = {}
for fn in sorted(glob.glob(f'{d}/{tag}_*.pkl')):
    c = pickle.load(open(fn, 'rb'))
    for f, v in c['frames'].items():
        if a <= f <= b: R[f] = [(oi, C.up(p)) for oi, p in v]
def outline(im, m, col, th=1):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, col, th)
cells = []
for f in range(a, b + 1, step):
    im = cv2.resize(clip.img(f), (C.W * 2, C.H * 2), interpolation=cv2.INTER_LINEAR)
    up2 = lambda m: cv2.resize(m.astype(np.uint8), (C.W * 2, C.H * 2), interpolation=cv2.INTER_NEAREST) > 0
    outline(im, up2(truth(f)), (0, 220, 0))
    hh = False
    for oi, m in R.get(f, []):
        if oi >= 100000: outline(im, up2(m), (255, 255, 0), 2); hh = True
        else: outline(im, up2(m), (255, 0, 255), 2)
    cv2.putText(im, f'{f}' + (' H' if hh else ''), (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cells.append(cv2.resize(im, (int(C.W * 0.9), int(C.H * 0.9)), interpolation=cv2.INTER_AREA))
while len(cells) % cols: cells.append(np.zeros_like(cells[0]))
rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82]); print(out)
