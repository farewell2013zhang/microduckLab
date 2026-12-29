"""t24/net23.py = t22/net22.py + per net frame "still" (s the target has been at <= 0.1 m/s, as kept3); writes t24/res.
t22/net22.py NAME CACHEDIR [TAG...]: design 055 T22 net-level mover recall / false blobs per cached net frame (raw net output
BEFORE the F1 epi gate, as cached by trk_r19b/trk_r22). Truth TRUTH=v19 (t19/truth/TAG.truth19.npz outline uvn, speed, dist) and the
scorer's vis (t19/truth/frames_TAG_rp_c3r_v19.npz: >= 40 visible box-colour px; truth-only, same for every arm).
Per net frame:
  det   target visible and >= max(1, min(32, 0.3 x outline area)) net-mask px inside the outline (+4 px)   [32 full px = 2 net px]
  nf0/1/2  false blobs: 8-conn components >= 64 px (4 net px) with no pixel within the outline +8 px (all blobs false when the
        outline is not in view); 0 = raw, 1 = blob mean epi >= 0.1 (F1 gate level), 2 = blob mean epi >= 4 (trust 'strong' level)
  fpx   false-blob pixels (raw); tpx target-overlap pixels
  dist, speed (m/s), turn = true camera rotation deg/frame (t19/res/rs_TAG.npz Rt_cv), vis, inv (outline in view), unk (unk19|amb)
Writes t22/res/net_NAME_TAG.npz. Prints one line per TAG."""
import sys, os, glob
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
name, CD = sys.argv[1], sys.argv[2]
TAGS = sys.argv[3:] or [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
K8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); K4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
for tag in TAGS:
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); VS = np.load(f'{N}/t19/truth/frames_{tag}_rp_c3r_v19.npz')['vis']
    Rt = np.load(f'{N}/t19/res/rs_{tag}.npz')['Rt_cv']
    SS = np.zeros(len(Z['speed'])); _c = 0
    for _i in range(len(SS)): _c = _c + 1 if Z['speed'][_i] <= 0.1 else 0; SS[_i] = _c / 15.0
    out = {k: [] for k in ('still', 'i', 'det', 'nf0', 'nf1', 'nf2', 'fpx', 'tpx', 'dist', 'speed', 'turn', 'vis', 'inv', 'unk', 'area')}
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f); z = {k: z[k] for k in z.files}
        for j in range(int(z['n'])):
            i = int(z[f'i_{j}']); sh = tuple(z[f'shape_{j}'])
            m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(np.uint8)
            sc = z[f'scs_{j}'].astype(np.float32)
            if sc.shape != sh: sc = cv2.resize(sc, (sh[1], sh[0]), interpolation=cv2.INTER_NEAREST)
            poly = np.zeros(sh, np.uint8); P = Z['uvn'][i]; P = P[~np.isnan(P[:, 0])]
            inv = bool(Z['inview'][i] > 0) and len(P) >= 3
            if inv: cv2.fillConvexPoly(poly, np.round(cv2.convexHull(P.astype(np.float32))).astype(np.int32), 1)
            area = int(poly.sum()); inv = inv and area > 0
            p4 = cv2.dilate(poly, K4) if inv else poly; p8 = cv2.dilate(poly, K8) if inv else poly
            tpx = int((m & p4).sum())
            vis = bool(VS[i]); det = vis and tpx >= max(1, min(32, 0.3 * area))
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            nf = [0, 0, 0]; fpx = 0
            for b in range(1, n):
                if st[b, cv2.CC_STAT_AREA] < 64: continue
                x, y, w, h = st[b, :4]; bl = lab[y:y + h, x:x + w] == b
                if inv and (p8[y:y + h, x:x + w][bl]).any(): continue
                e = float(sc[y:y + h, x:x + w][bl].mean()); nf[0] += 1; nf[1] += e >= 0.1; nf[2] += e >= 4.0; fpx += int(bl.sum())
            ang = 0.0 if i == 0 else float(np.degrees(np.arccos(np.clip((np.trace(Rt[i].T @ Rt[i - 1]) - 1) / 2, -1, 1))))
            for k, v in (('i', i), ('det', det), ('nf0', nf[0]), ('nf1', nf[1]), ('nf2', nf[2]), ('fpx', fpx), ('tpx', tpx), ('dist', Z['dist'][i]),
                         ('speed', Z['speed'][i]), ('still', SS[i]), ('turn', ang), ('vis', vis), ('inv', inv), ('unk', bool(Z['unk19'][i] > 0 or Z['amb'][i] > 0)), ('area', area)):
                out[k].append(v)
    o = {k: np.array(v) for k, v in out.items()}
    np.savez(f'{N}/t26b/res/net_{name}_{tag}.npz', **o)
    mv = o['vis'] & (o['speed'] > 0.1); stp = o['vis'] & (o['speed'] <= 0.1)
    print(f"{name} {tag} netfr {len(o['i'])} mover-recall {100*o['det'][mv].mean():.1f} (n {mv.sum()}) stopped-det {100*o['det'][stp].mean():.1f} (n {stp.sum()}) "
          f"false/fr raw {o['nf0'].mean():.2f} gate {o['nf1'].mean():.2f} strong {o['nf2'].mean():.2f}", flush=True)
