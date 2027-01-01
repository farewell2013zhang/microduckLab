"""t80/bt80.py SET TAG A B STEP OUTDIR: boundary stage drawings + numbers, old (reg75 + refine + propagation, det80b VISB=0) vs new
(bnd80 SEG=3: regions only from visible curves + completions, det80b VISB=1) over frames A..B (drawings every STEP frames).
Numbers per config: boundary px / frame, fraction of boundary px with contrast-to-texture ratio >= TV (3x3 max of the bnd80 CTR map,
the same map for both configs), frame-to-frame stability = fraction of boundary px of frame g that, carried to g+1 by the static law
(nearest tile homography of det80b pair(), after the pose rotation), land within 1 px of a boundary px of g+1.
Drawing columns: 1 original (clean) | 2 old raw reg75 | 3 old refined + propagated | 4 new visible edges (CTR colour) | 5 new regions
(propagated) | 6 new regions filled with their mean colour + truth mover (green) - the only column with truth."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import det80b as D, bnd80 as BN
N = D.N
sys.path.insert(0, f'{N}/t59')
H, W, Z = D.H, D.W, 3
st, tag, a, b, step, od = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
os.makedirs(od, exist_ok=True)
clip = D.C.clip_of(st, tag); pal = D.TX.palette(clip)
try:
    import truth59 as TR, lk51 as LK, render44 as R4; S = TR.seg(tag)
except Exception: S = None
F0 = D.Frames(clip, pal); F1 = D.Frames(clip, pal); F0.prev = F1.prev = None; F1.prevE = None; SG = {}
labs = {0: {}, 1: {}}; raw = {}; Cm = {}; Em = {}; tm = {}; T = {0: 0.0, 1: 0.0}
for g in range(a, b + 1):
    D.PR['VISB'] = 0; t0 = time.time(); R0 = D.regions(F0, g); T[0] += time.time() - t0; F0.prev = (g, R0['lab'].copy())
    D.PR['VISB'] = 1; t0 = time.time(); R1 = D.regions(F1, g); T[1] += time.time() - t0; F1.prev = (g, R1['lab'].copy())
    labs[0][g] = R0['lab']; labs[1][g] = R1['lab']; raw[g] = R0['lab0']; E = F1.get(g)['E']; Cm[g] = E['C']; Em[g] = E['Ev']; SG[g] = dict(F1.get(g)['seg3'], ntemp=E['ntemp'])
    for FF in (F0, F1):
        for k in [k for k in FF.get(g) if isinstance(k, tuple)]:
            if k != ('pair', 1): FF.get(g).pop(k)


def carry(g, lab):
    """fraction of boundary px of g landing within 1 px of a boundary px of g+1 under the static law."""
    P = D.pair(F1, g, 1, np.zeros((H, W), bool))
    if P is None or g + 1 not in lab: return np.nan
    bg = BN.bmap(lab[g]); ys, xs = np.nonzero(bg)
    if not len(ys): return np.nan
    Hs = [P['Hg']]; cen = [(H / 2, W / 2)]
    for (y0, y1, x0, x1), Hm, _ in P['tiles']: Hs.append(Hm); cen.append(((y0 + y1) / 2, (x0 + x1) / 2))
    cen = np.array(cen); dd = (ys[:, None] - cen[None, :, 0]) ** 2 + (xs[:, None] - cen[None, :, 1]) ** 2
    if len(Hs) > 1: dd[:, 0] = np.inf
    wi = np.argmin(dd, 1); qx = np.zeros(len(xs)); qy = np.zeros(len(xs))
    for i, Hm in enumerate(Hs):
        s = wi == i
        if not s.any(): continue
        M = P['Hr'] @ Hm; p = M @ np.stack([xs[s], ys[s], np.ones(s.sum())]); qx[s] = p[0] / p[2]; qy[s] = p[1] / p[2]
    qx = np.round(qx).astype(int); qy = np.round(qy).astype(int); ok = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
    b1 = cv2.dilate(BN.bmap(lab[g + 1]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return float(b1[qy[ok], qx[ok]].mean()) if ok.sum() else np.nan


res = {}
for name, L in (('raw', raw), ('old', labs[0]), ('new', labs[1])):
    nb = []; fv = []; stb = []
    for g in range(a, b + 1):
        n_, f_ = BN.metrics(L[g], Cm[g]); nb.append(n_); fv.append(f_)
        if g < b: stb.append(carry(g, L))
    res[name] = dict(bpx=round(float(np.mean(nb)), 1), vis=round(float(np.mean(fv)), 3), stab=round(float(np.nanmean(stb)), 3),
                     nreg=round(float(np.mean([int(L[g].max()) + 1 for g in range(a, b + 1)])), 1))
def oncurve(g, lab):
    """fraction of region-boundary px within 1 px of a visible curve / completion segment / texture-zone outline (and shares)."""
    b = BN.bmap(lab); nb = b.sum()
    if not nb: return 1.0, 1.0, 0.0, 0.0
    d3 = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    v = d3(Em[g]); c = d3(SG[g]['comp']) & ~v; z = d3(SG[g]['zo']) & ~v & ~c
    return float((b & (v | c)).sum() / nb), float((b & v).sum() / nb), float((b & c).sum() / nb), float((b & z).sum() / nb)


for name, L in (('raw', raw), ('old', labs[0]), ('new', labs[1])):
    oc = np.array([oncurve(g, L[g]) for g in range(a, b + 1)])
    res[name].update(oncv=round(float(oc[:, 0].mean()), 3), onv=round(float(oc[:, 1].mean()), 3), onc=round(float(oc[:, 2].mean()), 3), onz=round(float(oc[:, 3].mean()), 3))
def inner(g, lab):
    """fraction of kept visible curve px (not interior texture) farther than 1 px from every region boundary (curve inside a region)."""
    e = Em[g] & ~SG[g]['tex']; n = e.sum()
    if not n: return 0.0
    bb = cv2.dilate(BN.bmap(lab).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return float((e & ~bb).sum() / n)


res['new']['inner'] = round(float(np.mean([inner(g, labs[1][g]) for g in range(a, b + 1)])), 3)
res['new']['ntemp'] = round(float(np.mean([SG[g]['ntemp'] for g in range(a, b + 1)])), 1)
res['sec_per_frame'] = dict(old=round(T[0] / (b - a + 1), 3), new=round(T[1] / (b - a + 1), 3))
res['clip'] = f'{tag} {a}-{b}'
print(json.dumps(res), flush=True)
json.dump(res, open(f'{od}/metrics_{tag}_{a}_{b}.json', 'w'))


def legend(img, items):
    bar = np.full((18 * len(items) + 6, img.shape[1], 3), 255, np.uint8)
    for i, (t, c) in enumerate(items):
        cv2.rectangle(bar, (4, 4 + 18 * i), (16, 16 + 18 * i), c, -1); cv2.putText(bar, t, (22, 15 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    return np.concatenate([img, bar], 0)


big = lambda x: cv2.resize(x, (W * Z, H * Z), interpolation=cv2.INTER_NEAREST)
for g in range(a, b + 1, step):
    im = clip.img(g)
    p0 = big(im.copy())
    p1 = im.copy(); p1[BN.bmap(raw[g])] = (255, 0, 255); p1 = big(p1)
    p2 = im.copy(); p2[BN.bmap(labs[0][g])] = (0, 0, 255); p2 = big(p2)
    dim = (0.5 * im).astype(np.uint8); c = Cm[g]; e = Em[g]; sg = SG[g]
    p3 = dim.copy(); hot = np.clip((c - BN.P['CMIN']) / (2 * BN.P['TV']), 0, 1)
    p3[e] = np.stack([0 * hot[e], 255 * (1 - hot[e]) + 0, 255 * np.ones_like(hot[e])], 1).astype(np.uint8)
    CT = {'line': (255, 160, 0), 'T': (255, 255, 255), 'border': (160, 60, 0), 'path': (140, 255, 140)}
    p3[sg['SH']] = (0, 150, 0)
    for k_, c_ in CT.items():
        if k_ in sg['ctyp']: p3[sg['ctyp'][k_] & ~e] = c_
    p3 = big(p3)
    Eall = e | sg['comp']; ends_, _ = BN._ends(Eall & ~sg['tex'])
    for y_, x_, *_r in ends_: cv2.rectangle(p3, (x_ * Z, y_ * Z), (x_ * Z + Z - 1, y_ * Z + Z - 1), (255, 255, 0), -1)
    d3 = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    bb = BN.bmap(labs[1][g]); bv = bb & d3(e); bc = bb & ~bv & d3(sg['comp']); bz = bb & ~bv & ~bc & d3(sg['zo']); bo = bb & ~bv & ~bc & ~bz
    dang = e & ~sg['tex'] & ~d3(bb)
    p4 = im.copy(); p4[sg['tex']] = (255, 0, 255); p4[dang] = (200, 200, 200); p4[sg['SH'] & ~d3(bb)] = (0, 150, 0); p4[bv] = (0, 0, 255)
    for k_, c_ in CT.items():
        if k_ in sg['ctyp']: p4[bc & d3(sg['ctyp'][k_])] = c_
    p4[bz] = (0, 140, 255); p4[bo] = (255, 255, 0)
    p4 = big(p4)
    l1 = labs[1][g]; n = int(l1.max()) + 1; Lab = F1.get(g)['Lab'] if g in F1.c else cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    mu = np.stack([np.bincount(l1.ravel(), weights=im[..., j].ravel().astype(float), minlength=n) / np.maximum(np.bincount(l1.ravel(), minlength=n), 1) for j in range(3)], 1)
    p5 = mu[l1].astype(np.uint8); p5[BN.bmap(l1)] = (0, 0, 0); p5 = big(p5)
    if S is not None:
        t_ = LK.truth_half(S, clip.Z, g, R4)
        m2 = big(t_.astype(np.uint8)); cs, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(p5, cs, -1, (0, 255, 0), 2)
    r = res
    p0 = legend(p0, [('col 1: original frame, no overlay', (255, 255, 255))])
    p1 = legend(p1, [(f"col 2: OLD raw reg75 boundaries ({r['raw']['bpx']:.0f} px/f, vis {r['raw']['vis']:.2f}, stab {r['raw']['stab']:.2f})", (255, 0, 255))])
    p2 = legend(p2, [(f"col 3: OLD refined+propagated ({r['old']['bpx']:.0f} px/f, vis {r['old']['vis']:.2f}, stab {r['old']['stab']:.2f})", (0, 0, 255))])
    p3 = legend(p3, [('col 4: NEW kept visible curves, colour = contrast/texture:', (255, 255, 255)), (f"weakest kept (CTR ~{BN.P['CMIN']})", (0, 255, 255)), (f"strong (CTR >= {BN.P['CMIN'] + 2 * BN.P['TV']:.0f})", (0, 0, 255)), ('completion: straight/smooth continuation', (255, 160, 0)), ('completion: T-junction / contact-cover', (255, 255, 255)), ('completion: image border occludes', (160, 60, 0)), ('completion: path along a colour step', (140, 255, 140)), ('shadow-edge candidate (soft ramp, no boundary)', (0, 150, 0)), ('open curve end (gap left open)', (255, 255, 0))])
    p4 = legend(p4, [(f"col 5: NEW region boundaries ({r['new']['bpx']:.0f} px/f, stab {r['new']['stab']:.2f}, on curve {r['new']['oncv']:.2f})", (255, 255, 255)),
                     ('boundary on a visible curve', (0, 0, 255)), ('boundary on completion: continuation', (255, 160, 0)), ('boundary on completion: T-junction', (255, 255, 255)), ('boundary on completion: border', (160, 60, 0)), ('boundary on completion: colour-step path', (140, 255, 140)), ('boundary on a texture-zone outline', (0, 140, 255)),
                     ('boundary on nothing (should not occur)', (255, 255, 0)), ('interior texture edge (not a boundary)', (255, 0, 255)), ('curve inside a region (gap not closed)', (200, 200, 200)), ('shadow-edge candidate (not a boundary)', (0, 150, 0))])
    p5 = legend(p5, [('col 6: NEW regions, mean colour fill', (128, 128, 128)), ('truth mover (only here)', (0, 255, 0))])
    hh = max(p.shape[0] for p in (p0, p1, p2, p3, p4, p5))
    pad = lambda p: np.concatenate([p, np.full((hh - p.shape[0], p.shape[1], 3), 255, np.uint8)], 0)
    top = np.concatenate([pad(p) for p in (p0, p1, p2)], 1); bot = np.concatenate([pad(p) for p in (p3, p4, p5)], 1)
    out = np.concatenate([top, bot], 0)
    cv2.putText(out, f'{tag} f{g}', (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    cv2.imwrite(f'{od}/{tag}_{g:05d}.png', out)
print('drew', len(range(a, b + 1, step)))
