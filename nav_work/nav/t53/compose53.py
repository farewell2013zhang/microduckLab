"""t53/compose53.py TAG: build the fixed frame set t53/runs/TAG_frames (originals untouched in t34/runs).
Per frame flagged by scan53 (default-znear render != 1 cm render):
  v2: plus the whole mover box (1 cm and default render) and the clipped static geoms within OBJR=40 px of D (seg53.py maps);
  D = differing pixels (= what the 0.142 m near plane clipped away), opened 3x3, blobs >= MINBLOB px (drops depth-precision speckle);
  local alignment of the default render to the ORIGINAL frame (pose spline error, 0-5 px on fast turns): ECC translation on a band
  (BAND px) around D, start from phase correlation; the 1 cm render and D are shifted by it;
  fixed = original outside D(+1 px), shifted 1 cm render inside, plus ring pixels (4 px) where the original differs > 30 from it; saved JPEG Q92 (the recorder's quality, 4:2:0).
Every other frame: symlink to the original. Run files (jsonl, stamps, mover, index) symlinked into t53/runs. Optional 2nd arg a-b: only those frames (test).
Out: res/compose53_TAG.jsonl (per fixed frame: px replaced, shift, band residual before/after), logs line SUMMARY."""
import sys, os, glob, json, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44')
import render44 as R
MINBLOB = int(os.environ.get('MINBLOB', '30')); BAND = 40; RING = 4; OBJR = 40
SRC = f'{N}/t34/runs'; DST = f'{N}/t53/runs'


def dec(u): return np.ascontiguousarray(np.rot90(cv2.cvtColor(u.reshape(R.H, R.W, 2), cv2.COLOR_YUV2BGR_UYVY), R.ROT))


def clean(D):
    D = cv2.morphologyEx(D.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, l, st, _ = cv2.connectedComponentsWithStats(D)
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= MINBLOB
    return keep[l]


def align(o, a, M):
    """translation (dx, dy) that moves render a onto original o, fitted on band around M"""
    go = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype(np.float32); ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    band = (cv2.dilate(M.astype(np.uint8), np.ones((2 * BAND + 1, 2 * BAND + 1), np.uint8)) > 0) & ~(cv2.dilate(M.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    win = cv2.createHanningWindow(go.shape[::-1], cv2.CV_32F); (px, py), _ = cv2.phaseCorrelate(ga.copy(), go.copy(), win)
    W = np.array([[1, 0, px], [0, 1, py]], np.float32)
    try:
        _, W = cv2.findTransformECC(go, ga, W, cv2.MOTION_TRANSLATION, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4),
                                    band.astype(np.uint8), 5)
        ok = True
    except cv2.error:
        ok = False
    # ECC warps o-coords -> a-coords: a(x + W) ~ o(x); move a by -W. Candidates: none / phase / ECC; least band residual wins,
    # ties (within 0.05 grey) go to the smaller shift (ECC can wander on textureless bands)
    cands = [(0.0, 0.0, 'none'), (float(px), float(py), 'phase')] + ([(float(W[0, 2]), float(W[1, 2]), 'ecc')] if ok else [])
    sz = (go.shape[1], go.shape[0]); best = None
    for cx, cy, nm in cands:
        if np.hypot(cx, cy) > 12: continue
        gs = cv2.warpAffine(ga, np.array([[1, 0, -cx], [0, 1, -cy]], np.float32), sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rr = float(np.abs(go - gs)[band].mean()) if band.any() else 0.0
        if best is None or rr < best[0] - 0.05 or (abs(rr - best[0]) <= 0.05 and np.hypot(cx, cy) < np.hypot(best[1], best[2])): best = (rr, cx, cy, nm)
    res0 = float(np.abs(go - ga)[band].mean()) if band.any() else 0.0
    res1, dx, dy, nm = best
    A = np.array([[1, 0, -dx], [0, 1, -dy]], np.float32)
    return A, dict(dx=round(dx, 2), dy=round(dy, 2), ecc=ok, pick=nm, res0=round(res0, 2), res1=round(res1, 2), band=int(band.sum()))


if __name__ == '__main__':
    tag = sys.argv[1]; LO, HI = map(int, sys.argv[2].split('-')) if len(sys.argv) > 2 else (0, 10 ** 9)
    os.makedirs(f'{DST}/{tag}_frames', exist_ok=True)
    for p in glob.glob(f'{SRC}/*{tag}*'):
        q = f'{DST}/{os.path.basename(p)}'
        if p.endswith('_frames') or os.path.lexists(q): continue
        os.symlink(p, q)
    for p in glob.glob(f'{SRC}/{tag}_frames/*'):
        q = f'{DST}/{tag}_frames/{os.path.basename(p)}'
        if os.path.lexists(q): os.remove(q)
        os.symlink(p, q)
    out = open(f'{N}/t53/res/compose53_{tag}.jsonl' + ('' if len(sys.argv) < 3 else '.part'), 'w'); nfix = 0; npx = []
    for p in sorted(glob.glob(f'{N}/t53/rend/{tag}/f*.npz')):
        i = int(os.path.basename(p)[1:7])
        if not (LO <= i <= HI): continue
        z = np.load(p)
        D = np.rot90(np.unpackbits(z['diff'])[:R.H * R.W].reshape(R.H, R.W), R.ROT).astype(bool); M = clean(D)
        if not M.any(): continue
        o = cv2.imread(f'{SRC}/{tag}_frames/{i:06d}.jpg'); Ad = dec(z['ud']); A1 = dec(z['u1'])
        # v2: whole objects. The mover's own pose error (and the spline pose error on near walls) made the inserted part disagree
        # with the original's edges (s218 5352: false notch) -> replace the WHOLE mover box (where it is at 1 cm and at default
        # znear), and the clipped static geoms within OBJR px of D
        g = np.load(f'{N}/t53/rend/{tag}/g{i:06d}.npz'); G1 = np.rot90(g['g1'], R.ROT); Gd = np.rot90(g['gd'], R.ROT); mg = int(g['mg'])
        near = cv2.dilate(M.astype(np.uint8), np.ones((2 * OBJR + 1, 2 * OBJR + 1), np.uint8)) > 0; Mo = np.zeros_like(M); ks = []
        for k in np.unique(G1[M]):
            if k < 0: continue
            ks.append(int(k)); ob = (G1 == k) | (Gd == k)
            Mo |= ob if k == mg else ob & near
        M = M | Mo
        A, info = align(o, Ad, M); info['geoms'] = ks; info['mover'] = mg in ks
        sz = (o.shape[1], o.shape[0])
        A1s = cv2.warpAffine(A1, A, sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Ms = cv2.warpAffine(M.astype(np.uint8) * 255, A, sz, flags=cv2.INTER_LINEAR) > 127
        Ms = cv2.dilate(Ms.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        # ring (RING px) around it: the original's clip line is off D by the residual pose error -> replace ring pixels whose
        # original differs strongly from the aligned 1 cm render (leftover see-through seam)
        ring = (cv2.dilate(Ms.astype(np.uint8), np.ones((2 * RING + 1, 2 * RING + 1), np.uint8)) > 0) & ~Ms
        Ms |= ring & (np.abs(o.astype(np.int16) - A1s.astype(np.int16)).max(2) > 30)
        f = o.copy(); f[Ms] = A1s[Ms]
        q = f'{DST}/{tag}_frames/{i:06d}.jpg'; os.remove(q); cv2.imwrite(q, f, [cv2.IMWRITE_JPEG_QUALITY, 92])
        np.save(f'{N}/t53/rend/{tag}/m{i:06d}.npy', np.packbits(Ms))
        nfix += 1; npx.append(int(Ms.sum())); out.write(json.dumps(dict(i=i, px=int(Ms.sum()), raw=int(D.sum()), **info)) + '\n')
    out.close()
    R0 = [json.loads(l) for l in open(out.name)]
    r1 = np.array([r['res1'] for r in R0]) if R0 else np.zeros(1); e = sum(not r['ecc'] for r in R0); pk = {k: sum(r['pick'] == k for r in R0) for k in ('none', 'phase', 'ecc')}
    print(f'SUMMARY {tag} fixed {nfix} frames, px median {int(np.median(npx)) if npx else 0} max {max(npx) if npx else 0}; band residual after align median {np.median(r1):.2f} p90 {np.percentile(r1, 90):.2f}; ECC failed {e}; picked {pk}', flush=True)
