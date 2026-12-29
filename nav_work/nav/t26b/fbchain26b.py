"""t24/fbchain24.py NAME CACHEDIR [--draw]: false-blob persistence (the T24 main risk: a prior keeping false blobs alive) at net level.
Per net frame: false blobs = 8-conn mask components >= 64 px with no pixel within the v19 target outline + 8 px (as net23). A false blob
continues a chain when it overlaps (after a 9 px dilation) a false blob of the previous net frame. Prints chain stats pooled over the 12 recs:
false blobs/frame, mean chain length (net frames), share of false-blob frames in chains >= 8 (~1 s) and >= 23 (~3 s), the longest chain.
--draw: middle frame of the longest chain, original | result (magenta = mask of NAME, green = v19 truth), t24/draw/fbchain_NAME_TAG_fI_nN.jpg."""
import sys, glob, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/t19/truth')
name, CD = sys.argv[1], sys.argv[2]; DRAW = '--draw' in sys.argv
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
K8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); K9 = np.ones((9, 9), np.uint8)
L = []; nfr = 0; longest = (0, None, None, None); per = {}
for tag in TAGS:
    Z = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); prev = []; ch = []
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f); z = {k: z[k] for k in z.files}
        for j in range(int(z['n'])):
            i = int(z[f'i_{j}']); sh = tuple(z[f'shape_{j}'])
            m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(np.uint8)
            poly = np.zeros(sh, np.uint8); P = Z['uvn'][i]; P = P[~np.isnan(P[:, 0])]
            if bool(Z['inview'][i] > 0) and len(P) >= 3: cv2.fillConvexPoly(poly, np.round(cv2.convexHull(P.astype(np.float32))).astype(np.int32), 1)
            p8 = cv2.dilate(poly, K8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); cur = []
            for b in range(1, n):
                if st[b, cv2.CC_STAT_AREA] < 64: continue
                bl = (lab == b)
                if (p8[bl]).any(): continue
                d = cv2.dilate(bl.astype(np.uint8), K9) > 0
                c = 1 + max([pc for (pd, pc) in prev if (pd & d).any()], default=0); cur.append((d, c))
                if c > longest[0]: longest = (c, tag, i, None)
            # close chains of the previous frame that were not continued (count each blob-frame with its final chain length later)
            L.extend([c for (_, c) in cur]); prev = cur; nfr += 1
    per[tag] = longest
L = np.array(L)
# chain-length distribution of blob-frames by their running length (blob-frames that are at least k frames into a chain)
print(f"{name}: net frames {nfr}, false blobs/frame {len(L)/max(nfr,1):.3f}, blob-frames >= 8 into a chain {100*(L>=8).mean():.1f}% "
      f"(per frame {(L>=8).sum()/nfr:.3f}), >= 23 {100*(L>=23).mean():.2f}% (per frame {(L>=23).sum()/nfr:.4f}), longest chain {longest[0]} net frames ({longest[0]/7.5:.1f} s) {longest[1]} end f{longest[2]}")
if DRAW and longest[1]:
    from load import load
    from truth19 import truth_v19
    c, tag, iend, _ = longest; imid = iend - c  # chain started ~c net frames (2 camera frames each) before its end; draw the middle
    imid = iend - c  # = middle in camera frames (c net frames = 2c camera frames, middle = c camera frames back)
    Zt = np.load(f'{N}/t19/truth/{tag}.truth19.npz'); Zt = {k: Zt[k] for k in Zt.files}; F = load(tag, f'{N}/t9/runs')['F']
    best = None
    for f in sorted(glob.glob(f'{CD}/{tag}.c*.npz')):
        z = np.load(f)
        for j in range(int(z['n'])):
            if int(z[f'i_{j}']) <= imid: best = (f, j)
    z = np.load(best[0]); j = best[1]; i = int(z[f'i_{j}']); sh = tuple(z[f'shape_{j}'])
    m = np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(bool)
    bgr = cv2.imread(F['path'][i]); res = bgr.copy(); tm = truth_v19(bgr, Zt, i)[0]
    res[m] = (0.5 * res[m] + [127, 0, 127]).astype(np.uint8); res[tm] = (0.5 * res[tm] + [0, 127, 0]).astype(np.uint8)
    cv2.putText(res, f"{name} false-blob chain {c} net fr ({c/7.5:.1f}s) f{i} (chain end f{iend})", (4, 20), 0, 0.45, (255, 255, 255), 1)
    p = f'{N}/t26b/draw/fbchain_{name}_{tag}_f{i}_n{c}.jpg'
    cv2.imwrite(p, cv2.resize(np.hstack([bgr, res]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(p)
