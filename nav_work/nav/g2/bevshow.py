import sys, json, math, numpy as np, cv2
seed = int(sys.argv[1]); sys.argv = sys.argv[:1]
import camfit as C, bev
Fz = np.load(f'camfit_s{seed}.npy'); CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
Rr = [json.loads(l) for l in open(f'{C.NAV}/mc_s{seed}_L1.jsonl') if l.startswith('{"d_odom')]
wall = np.array([r['wall'] for r in Rr]); W = dict(l.split() for l in open(f'{CAM}/index.txt'))
cols = []
for row in Fz:
    n = '%05d' % int(row[0]); t = Rr[int(np.argmin(abs(wall - float(W[n]))))]['truth']
    C.render(t, row[1:7]); pos, R = C.camstate(); img = cv2.imread(f'{CAM}/{n}.jpg')
    B, m = bev.make(img, pos, R, wallmask=False); _, m2 = bev.make(img, pos, R)
    gx, gy, h = bev.ground_frame(pos, R)
    i, j = np.meshgrid(np.arange(bev.NX), np.arange(bev.NY), indexing='ij')
    fw = (i + .5) * bev.RES; lt = (bev.NY / 2 - j - .5) * bev.RES
    X = gx + fw * math.cos(h) - lt * math.sin(h); Y = gy + fw * math.sin(h) + lt * math.cos(h)
    ii = ((X - bev.TX0) / bev.TR).astype(int); jj = ((Y - bev.TY0) / bev.TR).astype(int)
    occ = bev.OCC[np.clip(jj, 0, bev.OCC.shape[0] - 1), np.clip(ii, 0, bev.OCC.shape[1] - 1)]
    o = B.astype(np.uint8); o[~m] = 40; o[occ] = (0, 0, 255); o[m & ~m2 & ~occ] = (o[m & ~m2 & ~occ] * 0.5).astype(np.uint8)
    o = cv2.resize(o[::-1], (bev.NY * 4, bev.NX * 4), interpolation=cv2.INTER_NEAREST)  # forward = up
    cols.append(np.vstack([cv2.resize(img, (320, 569)), o[:400 * 0 + 400]]))
cv2.imwrite(f'bevshow_s{seed}.jpg', cv2.resize(np.hstack(cols), None, fx=0.6, fy=0.6))
