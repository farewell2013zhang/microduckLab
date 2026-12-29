"""t59/refl59.py SETNAME CDIR DET TAG...: re-count drawset59 scored frames with the user rule of 2026-12-25: a mover's own reflection
(mirror image below its floor contact) is NOT false and NOT spill; it is its own, lower-priority class 'refl'.
Reflection test: >= 60 % of the blob/region lies inside the truth mask mirrored about its bottom row (dilated 17 px half-res), centroid below that row.
-> res/sets/refl_SET_DET.txt (counts line + per-frame lines)."""
import sys, os, json
import numpy as np, cv2
import drawset59 as DS
from drawset59 import M, CL, E, R4, LK, TR, MN, K9, K17
def mirror(tmh):
    """truth rows/cols; vision-sim movers float, so the floor mirror plane (shadow line) is below the truth bottom: test by columns, not exact mirror"""
    ys = np.where(tmh.any(1))[0]; xs = np.where(tmh.any(0))[0]
    if len(ys) == 0: return None, None
    return (int(xs.min()), int(xs.max()), int(ys.max()) - int(ys.min()) + 1), int(ys.max())
def isrefl(m, mir, yb):
    """reflection: blob wholly below the mover, >= 60 % of its columns inside the mover's columns (+-4 px), width <= 1.6 x mover width (partial reflections are thin slivers), top within 4 mover heights"""
    if mir is None: return False
    x0, x1, h = mir; yy, xx = np.where(m)
    if len(yy) == 0 or yy.min() <= yb or yy.min() - yb > 4 * h: return False
    cols = np.unique(xx); w = cols.max() - cols.min() + 1; tw = x1 - x0 + 1
    return ((cols >= x0 - 4) & (cols <= x1 + 4)).mean() >= 0.6 and w <= 1.6 * tw
name, cdir, det, tags = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
cnt = dict(false=0, spill_major=0, spill_minor=0, miss=0, refl=0, false_old=0, spill_major_old=0); L = []
for tag in tags:
    clip = M.Clip(tag); Z = clip.Z; T = clip.T; S = TR.seg(tag); FR = DS.frames(f"/Users/samsung-pc/MicroduckLab/nav_work/nav/t59/out/sets/{cdir}/{det}", tag); ev = set()
    for c in E.cases_of(tag):
        for W in (0.5, 1.0):
            i0, i1 = E.windows(tag, T, c, W); ev.update(f for f in range(i0, i1 + 1) if f in FR and S['pok'][f] and not CL.clipped(tag, f))
    for f in sorted(ev):
        tmh = LK.truth_half(S, Z, f, R4); d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
        sp = float(Z['tspeed'][f]); npx = int(Z['npx'][f]); regs = FR[f]; mir, yb = mirror(tmh)
        hit = False; fl = False; fl_old = False; rf = False
        for m in regs:
            ar = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
            if i16 < 0.1 * ar:
                fl_old = True
                if isrefl(m, mir, yb): rf = True
                else: fl = True
            elif (i8 >= 0.3 * ar or i8 >= 75) and npx >= 40 and sp >= 0.05: hit = True
        bl0 = LK.leak_blobs(regs, tmh); bl = [b for b in bl0 if not isrefl(b[3], mir, yb)]
        if len(bl) < len(bl0): rf = True
        # a false region already removed as reflection also must not count as spill
        miss = npx >= 300 and sp > 0.1 and not hit
        kd = MN.frame_kind(clip.img(f), bl, tmh)[0] if bl else None
        kd0 = MN.frame_kind(clip.img(f), bl0, tmh)[0] if bl0 else None
        cnt['false'] += fl; cnt['false_old'] += fl_old; cnt['miss'] += miss; cnt['refl'] += rf
        if kd: cnt['spill_' + kd] += 1
        if kd0 == 'major': cnt['spill_major_old'] += 1
        if fl or kd or rf or miss: L.append(f"{tag} {f} {'FALSE ' if fl else ''}{('SPILL_' + kd.upper() + ' ') if kd else ''}{'REFL ' if rf else ''}{'MISS' if miss else ''}")
open(f'res/sets/refl_{name}_{det}.txt', 'w').write(f'# {name} {det} {json.dumps(cnt)}\n' + '\n'.join(L) + '\n')
print(name, det, cnt)
