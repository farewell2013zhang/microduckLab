"""t69/probe69.py OUT SET:TAG:FRAME[:K] ...: segmentation probe pictures (no evaluation). Per frame one sheet:
original | colour-piece fragments | tex69 regions (outlines + random fills) [| zoom x4 of the truth animal K: original / pieces / regions].
Summary lines (pieces, regions, region holding the truth animal: its size, truth px inside, truth fraction) -> stdout."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C, numpy as np, cv2, tex69 as TX
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
rng = np.random.RandomState(7); COL = rng.randint(40, 255, (100000, 3)).astype(np.uint8)
def fill(lab, img):
    v = (0.35 * img + 0.65 * COL[lab % 100000]).astype(np.uint8)
    e = (lab[:, 1:] != lab[:, :-1]); v[:, 1:][e] = 0; e = (lab[1:] != lab[:-1]); v[1:][e] = 0; return v
for spec in sys.argv[2:]:
    p = spec.split(':'); st, tag, f = p[0], p[1], int(p[2]); K = int(p[3]) if len(p) > 3 else None
    clip = C.clip_of(st, tag); img = clip.img(f); pal = TX.palette(clip); info = {}
    t0 = time.time(); S = TX.segment(img, pal, info=info); dt = time.time() - t0
    # temporal version (previous frame regions warped by rotation)
    Sp = TX.segment(clip.img(f - 1), pal); R_, _ = clip.rel(f - 1, f); Hm = C.M.KH @ R_ @ np.linalg.inv(C.M.KH)
    pw = cv2.warpPerspective((Sp['lab'] + 1).astype(np.float32), Hm, (C.W, C.H), flags=cv2.INTER_NEAREST, borderValue=0).astype(np.int32) - 1
    info2 = {}; S2 = TX.segment(img, pal, prev=pw, info=info2)
    pan = [img, fill(S['plab'], img), fill(S['lab'], img), fill(S2['lab'], img)]
    sheet = np.hstack([cv2.resize(x, (C.W * 2, C.H * 2), interpolation=cv2.INTER_NEAREST) for x in pan])
    line = f"{tag} {f} pieces {info['npieces']} regions {info['nregions']} (temporal {info2['nregions']}) scales {info['scale_hist']} refused {info['refused']} {dt*1000:.0f} ms"
    if K is not None and st.startswith('yard'):
        tm = cv2.imread(f'{C.N}/t61/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
        tm = cv2.resize((tm == 10 + K).astype(np.uint8), (C.W, C.H), interpolation=cv2.INTER_AREA) > 0
        if tm.any():
            for nm, SS in (('single', S), ('temporal', S2)):
                lb = SS['lab']; ins = np.bincount(lb[tm], minlength=SS['n']); r = int(np.argmax(ins)); tot = int((lb == r).sum())
                big = np.bincount(lb.ravel()); line += f" | {nm}: truth {int(tm.sum())} px, main region {r}: {tot} px, truth in it {int(ins[r])} ({ins[r]/tm.sum():.2f}), region purity {ins[r]/tot:.2f}, n regions on truth {int((ins >= 3).sum())}"
            ys, xs = np.nonzero(tm); cy, cx = int(ys.mean()), int(xs.mean()); R = 24
            y0, x0 = max(0, min(C.H - 2 * R, cy - R)), max(0, min(C.W - 2 * R, cx - R))
            zz = []
            for x in pan:
                z = cv2.resize(x[y0:y0 + 2 * R, x0:x0 + 2 * R], (8 * R, 8 * R), interpolation=cv2.INTER_NEAREST)
                cs, _ = cv2.findContours(cv2.resize(tm[y0:y0 + 2 * R, x0:x0 + 2 * R].astype(np.uint8), (8 * R, 8 * R), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(z, cs, -1, (0, 255, 0), 1); zz.append(z)
            zs = np.hstack(zz); zs = cv2.resize(zs, (sheet.shape[1], int(zs.shape[0] * sheet.shape[1] / zs.shape[1])))
            sheet = np.vstack([sheet, zs])
    for i, t in enumerate(['original', 'colour pieces %d' % info['npieces'], 'tex69 %d' % info['nregions'], 'tex69+prev %d' % info2['nregions']]):
        cv2.putText(sheet, t, (i * C.W * 2 + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    sheet = cv2.resize(sheet, (sheet.shape[1] * 3 // 4, sheet.shape[0] * 3 // 4), interpolation=cv2.INTER_AREA)
    fn = f'{out}/{tag}_{f}.jpg'; cv2.imwrite(fn, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85]); print(line)
