"""t79/birdiou79.py DIR_A DIR_B [NAME_A NAME_B]: per-frame IoU of the yard bird (y61c_l_s603, truth agent 0 = class 10, f161-206): best output
region vs the truth mask, exactly the yard scorer's definition (score79.py: draw60.unpack / draw60.half, (H, W) = (320, 180) portrait half res,
IoU of the best region). T78's birdiou78 resized the truth to (180, 320) (cv2 (w, h) order swapped) and reshaped the output masks to that
transposed shape: the IoU compared transposed garbage (0.023). Prints per-frame rows and the means (all frames / frames where both have output)."""
import sys, glob, pickle, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t60')
from draw60 import unpack, half, H, W
TAG = 'y61c_l_s603'; TR = f'{N}/t61/truth/{TAG}'
def load(d):
    FR = {}
    for fn in sorted(glob.glob(f'{d}/{TAG}_*.pkl')):
        for f, v in pickle.load(open(fn, 'rb'))['frames'].items(): FR[f] = [p for _, p in v]
    return FR
def iou(FR, f, t):
    if f not in FR or not FR[f]: return None
    return max(float((unpack(p) & t).sum() / max((unpack(p) | t).sum(), 1)) for p in FR[f])
A, B = load(sys.argv[1]), load(sys.argv[2]); na, nb = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ('A', 'B'); ra = []; rb = []; both = []
print('frame truth_px', na, nb)
for f in range(161, 207):
    cl = cv2.imread(f'{TR}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
    if cl is None: continue
    t = half(cl == 10)
    if t.sum() == 0: continue
    a, b = iou(A, f, t), iou(B, f, t); ra.append(a or 0.0); rb.append(b or 0.0)
    if a is not None and b is not None: both.append((a, b))
    print(f, int(t.sum()), None if a is None else round(a, 3), None if b is None else round(b, 3))
print('mean IoU over %d truth frames: %s %.3f  %s %.3f | frames with output in both (%d): %.3f / %.3f' % (len(ra), na, np.mean(ra), nb, np.mean(rb), len(both),
      np.mean([x for x, _ in both]) if both else 0, np.mean([y for _, y in both]) if both else 0))
