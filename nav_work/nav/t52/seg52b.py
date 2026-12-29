"""t52/seg52b.py (V2: ex52b = face join + spill pruning; st carries extra per-frame info for the requirement tables): segment logic on top of T51 (frozen eval51 config) with the "explain the video" layer (ex52).
1. T51 objects (strict-seed chains) are the only way a new object appears (0-false property of the strict one-body test kept).
2. ANCHOR: on up to NANC seed frames the hypotheses (T51 bodies, T51 carried outline, motion-evidence components, graph cuts
   from each seed's own motion, refit iteration, zone snaps) are scored by the explanation energy; anchor = the frame whose best
   hypothesis explains the video best (max gain over static). No seed frame with gain > 0 -> object dropped (nothing beats static).
3. CARRY forward / backward from the anchor: the previous outline is moved by its OWN fitted motion (lag +-1, then the sensor
   rotation), and at the new frame hypotheses are regenerated around it and re-scored; every carried frame is re-checked:
   pos = best gain > 0 (beats static); ct = cannot tell (gain <= 0 but data gain > -GNEG); else miss. Stop after NMISS misses in a
   row, NCT cannot-tell frames in a row, or when the outline leaves the image. Gaps <= 2 frames between accepted frames are filled
   with the carried outline. Segment = first..last accepted frame (leading / trailing cannot-tell frames beyond CTEND dropped)."""
import os, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t52'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t51')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, seg51 as SG, core51 as C, eval51 as E, ex52b as X
PS2 = dict(NANC=8, GNEG=60.0, NMISS=3, NCT=4, CTEND=2, ROI=41, CIOU=0.3, VETO=1, GAPF=0, VIEWF=0.25, OWNOV=0.5, ANCF=1.5, GROW=1.35, GADD=300)


def xinfo(b):
    return None if b is None else dict(beh=b['beh'], nbeh=b['nbeh'], behpx=b['beh'] / max(b['nbeh'], 1), area=b['area'],
                                       prune=b.get('prune'), pre=b.get('pre'), rel=b['rel'], nl=b['nl'])


def warp_on(clip, D, h, L):
    """outline h (dict with mask, ob) of frame D['r'] moved to frame r+L: own field at lag L (else the static field), splat in r's
    rotation-prewarped coords, then the sensor rotation into r+L's image"""
    r = D['r']
    if L not in D['lags']: return None
    ob = h.get('ob') or {}
    if L in ob: fld = X.eval_field(ob[L])
    elif -L in ob: fld = -X.eval_field(ob[-L])   # V2: own motion unknown this way (e.g. leaving the view): smooth-motion extrapolation from the other side
    else: fld = X.bg_field(D, h['mask'])[L]
    m = X.splat(h['mask'], fld)
    Hm = C._hom(clip, r, r + L)
    return cv2.warpPerspective(m.astype(np.uint8), Hm, (X.W, X.H), flags=cv2.INTER_NEAREST) > 0


def inview_frac(clip, D, h, L):
    """V2b 'left the view' test: fraction of the outline's pixels whose predicted position at r+L (own field / mirrored / static,
    then the sensor rotation) stays inside the image, computed WITHOUT clipping (splat clips, so wm.sum() alone cannot tell)"""
    r = D['r']
    if L not in D['lags']: return 0.0
    ob = h.get('ob') or {}
    if L in ob: fld = X.eval_field(ob[L])
    elif -L in ob: fld = -X.eval_field(ob[-L])
    else: fld = X.bg_field(D, h['mask'])[L]
    ys, xs = np.nonzero(h['mask'])
    if len(xs) == 0: return 0.0
    p = np.stack([xs + fld[ys, xs, 0], ys + fld[ys, xs, 1]], -1).astype(np.float32)[None]
    q = cv2.perspectiveTransform(p, C._hom(clip, r, r + L))[0]
    k = (q[:, 0] >= 0) & (q[:, 0] < X.W) & (q[:, 1] >= 0) & (q[:, 1] < X.H)
    return float(k.mean())


def occ_of(clip, g, track):
    """{L: the object's own accepted outline at g+L, in g's rotation-prewarped coords} for already-known frames (requirement 3: the
    background hidden by the object at g+L is not held against the static explanation)"""
    out = {}
    for L in X.XP['LAGS']:
        k = g + L
        if k in track and 0 <= k < clip.n:
            out[L] = cv2.warpPerspective(track[k].astype(np.uint8), C._hom(clip, g, k), (X.W, X.H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    return out


def frame_hyp(clip, g, seeds, roi=None, keep=None, occ=None, amax=None):
    D = X.frame_data(clip, g)
    near = np.zeros((X.H, X.W), bool)
    for _, s in seeds: near |= s
    if roi is None: roi = cv2.dilate(near.astype(np.uint8), np.ones((PS2['ROI'] * 2 + 1,) * 2, np.uint8)) > 0
    sd = list(seeds) + [x for x in X.ev_seeds(D, near, roi) if x[0] == 'evbig']
    best, tab = X.best_hyp(D, sd, roi, keep, occ, amax)
    return best, tab, D


def run(clip, frames, log=print, keep_tab=False):
    frames = sorted(frames); f0, f1 = frames[0], frames[-1]
    res0, B = SG.run(clip, frames, None, log=lambda s: None, store=False)
    out = {}; T = {}
    for oi, o in res0.items():
        sf = sorted(set(o['seeds'])); cf = sf[::max(1, len(sf) // PS2['NANC'])][:PS2['NANC'] + 1]
        anc = None
        for f in cf:
            seeds = [('t51', B[f][i]['body']) for (g, i) in o['nodes'] if g == f]
            if f in o['track']: seeds.append(('t51c', o['track'][f]))
            su = np.zeros((X.H, X.W), bool)
            for _, s_ in seeds: su |= s_
            # V2b: the anchor refines the T51 seed, it may not grow beyond ANCF x the seed (c1 2645: an evbig cut 3x the box won)
            best, tab, _ = frame_hyp(clip, f, seeds, keep=su, amax=PS2['ANCF'] * su.sum())
            if best is not None: T.setdefault(oi, {})[f] = tab if keep_tab else None
            if best is not None and best['gain'] > 0 and (anc is None or best['gain'] > anc[1]['gain']): anc = (f, best)
        if anc is None:
            log(f"object {oi} (T51 {o['start']}-{o['end']}): VETO no hypothesis beats static on {len(cf)} seed frames"); 
            if PS2['VETO']: continue
            out[oi] = o; continue
        fa, ha = anc; track = {fa: ha['mask']}; st = {fa: ('anchor', ha['gain'], ha['name'], xinfo(ha))}
        for step in (1, -1):
            h = ha; f = fa; miss = 0; ct = 0; g = fa
            while True:
                g = g + step
                if g < f0 or g > f1: break
                D = X.frame_data(clip, f); L = g - f
                wm = warp_on(clip, D, h, L)
                if wm is None or wm.sum() < X.XP['MINV']: st[g] = ('left view', 0, ''); break
                if inview_frac(clip, D, h, L) < PS2['VIEWF']: st[g] = ('left view', 0, ''); break
                seeds = [('carr', wm)] + [('t51', b['body']) for b in B.get(g, []) if (b['strict'] or b['ok']) and Q.iou(b['body'], wm) >= 0.2]
                best, tab, _ = frame_hyp(clip, g, seeds, keep=wm, occ=occ_of(clip, g, track), amax=PS2['GROW'] * max(wm.sum(), h['mask'].sum()) + PS2['GADD'])   # V2b: growth cap vs the larger of prediction / last outline (recovery after a squashed prediction allowed)
                if keep_tab: T.setdefault(oi, {})[g] = tab
                if best is not None and (Q.iou(best['mask'], wm) >= PS2['CIOU'] or (best['mask'] & wm).sum() >= 0.5 * wm.sum()) and (best['mask'] & wm).sum() >= PS2['OWNOV'] * best['mask'].sum() and best['gain'] > 0:
                    kind = 'pos'; ct = 0
                elif best is not None and (Q.iou(best['mask'], wm) >= PS2['CIOU'] or (best['mask'] & wm).sum() >= 0.5 * wm.sum()) and (best['mask'] & wm).sum() >= PS2['OWNOV'] * best['mask'].sum() and best['dgain'] > -PS2['GNEG']:
                    kind = 'ct'; ct += 1
                else: kind = 'miss'
                st[g] = (kind, best['gain'] if best else None, best['name'] if best else '', xinfo(best))
                if kind == 'miss':
                    miss += 1
                    if miss >= PS2['NMISS']: break
                    continue
                if ct > PS2['NCT']: break
                miss = 0; track[g] = best['mask']; h = best; f = g
        acc = sorted(track)
        # trim leading / trailing cannot-tell runs beyond CTEND frames
        pos = [g for g in acc if st[g][0] in ('pos', 'anchor')]
        a_, b_ = pos[0], pos[-1]
        lead = [g for g in acc if g < a_]; trail = [g for g in acc if g > b_]
        keepf = set(g for g in acc if a_ <= g <= b_) | set(lead[-PS2['CTEND']:]) | set(trail[:PS2['CTEND']])
        track = {g: m for g, m in track.items() if g in keepf}
        acc = sorted(track)
        for g in range(acc[0], acc[-1] + 1):   # gap fill <= 2 frames (V2: off by default, GAPF=0: a stale outline spills)
            if g not in track and PS2['GAPF']:
                p_ = max(x for x in acc if x < g); n_ = min(x for x in acc if x > g)
                if n_ - p_ <= 3:
                    w_ = SG.warp_mask(clip, track[p_], p_, g); track[g] = w_; st[g] = ('gapfill', 0, '')
        log(f"object {oi} (T51 {o['start']}-{o['end']}): anchor {fa} gain {ha['gain']:.0f} ({ha['name']}) -> segment {min(track)}-{max(track)}")
        out[oi] = dict(track=track, start=min(track), end=max(track), seeds=sf, nodes=o['nodes'], st=st, t51=(o['start'], o['end']))
    # duplicates: two objects with the same outline on most common frames -> keep the longer
    ks = sorted(out, key=lambda k: -(out[k]['end'] - out[k]['start']))
    for i, a in enumerate(ks):
        if a not in out: continue
        for b in ks[i + 1:]:
            if b not in out: continue
            cm = set(out[a]['track']) & set(out[b]['track'])
            if cm and np.mean([Q.iou(out[a]['track'][g], out[b]['track'][g]) >= 0.5 for g in cm]) >= 0.5:
                log(f"object {b} duplicate of {a}: dropped"); out.pop(b)
    return out, B, T
