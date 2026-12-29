# drawpair.py SEED OUT a b [a b ...]: per pair one row: frame a | frame b | BEV a | BEV b | b put on a by the estimate |
# b put on a by the truth (BEVs forward = up, 2 px per cell; grey = no data).
import sys, math, numpy as np, cv2
seed, out, ps = sys.argv[1], sys.argv[2], list(map(int, sys.argv[3:])); sys.argv = ['x', seed, '4', 'kappa']
exec(open('bevpair.py').read().split('rows, tp = [], []')[0])
def place(B, Bm, th, dfw, dlt):
    Br, Brm = bev.rot(B, Bm, th)
    M = np.float32([[1, 0, -dlt / bev.RES], [0, 1, dfw / bev.RES]])  # cols: lt decreases with col
    return cv2.warpAffine(Br, M, (bev.NY, bev.NX)), cv2.warpAffine(Brm.astype(np.uint8), M, (bev.NY, bev.NX), flags=cv2.INTER_NEAREST) > 0
def show(B, m):
    o = cv2.cvtColor(np.clip(B, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR); o[~m] = 60
    return cv2.resize(o[::-1], (bev.NY * 3, bev.NX * 3), interpolation=cv2.INTER_NEAREST)
def blend(A, Am, B, Bm):
    o = show(A, Am).astype(np.float32); p = show(B, Bm).astype(np.float32); m = cv2.resize(Bm[::-1].astype(np.uint8), (bev.NY * 3, bev.NX * 3), interpolation=cv2.INTER_NEAREST) > 0
    o[m] = 0.5 * o[m] + 0.5 * p[m]; return o.astype(np.uint8)
rowsimg = []
for a, b in zip(ps[::2], ps[1::2]):
    s, n, th, dfw, dlt = pair(a, b); tt = rel(fr[a][3], fr[b][3])
    _, A, Am, _ = fr[a]; _, B, Bm, _ = fr[b]
    ia = cv2.resize(cv2.imread(f'{CAM}/{a:05d}.jpg'), (169, 300)); ib = cv2.resize(cv2.imread(f'{CAM}/{b:05d}.jpg'), (169, 300))
    ims = [show(A, Am), show(B, Bm)]
    ims.append(blend(A, Am, *place(B, Bm, th, dfw, dlt)) if not np.isnan(th) else show(A, Am))
    ims.append(blend(A, Am, *place(B, Bm, *tt)))
    ims = [cv2.resize(x, (240, 300)) for x in ims]
    r = np.hstack([ia, ib] + ims)
    cv2.putText(r, f'{a}-{b} score {s:.2f} est th {math.degrees(th):+.0f} ({dfw:+.2f},{dlt:+.2f}) true {math.degrees(tt[0]):+.0f} ({tt[1]:+.2f},{tt[2]:+.2f})', (5, 18), 0, 0.5, (0, 0, 255), 1)
    rowsimg.append(r)
cv2.imwrite(out, np.vstack(rowsimg))
