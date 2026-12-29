"""t22/roc22.py NAME CACHEDIR: operating-point check without retraining. Mask = net moving-class prob q_lo (cached, 8 bit, net res 160x90)
>= threshold, every 4th cached net frame of the 12 recs; target det / false blobs as net22 at net res (outline x0.25, +1 px det, +2 px false,
blob >= 4 px). Prints mover recall and false blobs/frame per threshold. NOTE: approximates the real decision (argmax over 5 weighted classes)."""
import sys, glob, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; name, CD = sys.argv[1:3]
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
TH = [0.8, 0.9, 0.94, 0.96, 0.97, 0.98, 0.99, 0.995]; R = {t: [0, 0, 0] for t in TH}; nfr = 0; nmv = 0
K3 = np.ones((3, 3), np.uint8); K5 = np.ones((5, 5), np.uint8)
for tag in TAGS:
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); VS = np.load(f'{N}/t19/truth/frames_{tag}_rp_c3r_v19.npz')['vis']
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f); z = {k: z[k] for k in z.files}
        for j in range(0, int(z['n']), 4):
            i = int(z[f'i_{j}']); q = z[f'q_lo_{j}'].astype(np.float32) / 255; h, w = q.shape
            poly = np.zeros((h, w), np.uint8); P = Z['uvn'][i]; P = P[~np.isnan(P[:, 0])] * (w / 360.0)
            inv = Z['inview'][i] > 0 and len(P) >= 3
            if inv: cv2.fillConvexPoly(poly, np.round(cv2.convexHull(P.astype(np.float32))).astype(np.int32), 1)
            p1, p2 = cv2.dilate(poly, K3), cv2.dilate(poly, K5); mv = bool(VS[i]) and Z['speed'][i] > 0.1; nfr += 1; nmv += mv
            for t in TH:
                m = (q >= t).astype(np.uint8)
                if mv: R[t][0] += int((m & p1).sum() >= max(1, min(2, 0.3 * poly.sum())))
                n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
                for b in range(1, n):
                    if st[b, 4] < 4: continue
                    if inv and p2[lab == b].any(): continue
                    R[t][1] += 1
print(f'{name} q_lo shape {h}x{w} frames {nfr} moving-visible {nmv}')
for t in TH: print(f'{name} th {t:4.2f} mover recall {100*R[t][0]/max(nmv,1):5.1f}  false blobs/frame {R[t][1]/nfr:.3f}')
