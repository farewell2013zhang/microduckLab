"""t78/birdiou78.py DIR_T76 DIR_X [NAME]: per-frame IoU of the yard bird (y61c_l_s603, truth agent 0, f161-206): best output region vs the truth mask (score76 definition, half res). Prints per-frame rows and the mean."""
import sys, glob, pickle, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; TAG = 'y61c_l_s603'; TR = f'{N}/t61/truth/{TAG}'
def load(d):
    FR = {}
    for fn in sorted(glob.glob(f'{d}/{TAG}_*.pkl')):
        for f, v in pickle.load(open(fn, 'rb'))['frames'].items(): FR[f] = [p for _, p in v]
    return FR
def iou(FR, f, t):
    if f not in FR: return None
    ms = [np.unpackbits(p)[:t.size].reshape(t.shape).astype(bool) for p in FR[f]]
    return max([float((m & t).sum() / max((m | t).sum(), 1)) for m in ms] + [0.0])     # = score76 IoU (best region)
A, B = load(sys.argv[1]), load(sys.argv[2]); ra = []; rb = []
for f in range(161, 207):
    cl = cv2.imread(f'{TR}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
    if cl is None: continue
    t = cv2.resize((cl == 10).astype(np.uint8), (320, 180), interpolation=cv2.INTER_NEAREST) > 0
    if t.sum() == 0: continue
    a, b = iou(A, f, t), iou(B, f, t); ra.append(a or 0.0); rb.append(b or 0.0)
    print(f, int(t.sum()), None if a is None else round(a, 3), None if b is None else round(b, 3))
print('mean IoU T76 %.3f  %s %.3f  frames %d' % (np.mean(ra), sys.argv[3] if len(sys.argv) > 3 else 'X', np.mean(rb), len(ra)))
