"""t63/seg63.py = t62/seg62.py + T63 flag PS3 BC (bc63: boundary-checked whole-object body for non-strict bodies with contradiction px,
plus positive-evidence merge of adjacent bodies; a replaced / merged body is strict only through verify with the verified-boundary ring,
then the same contra (with BVEL) / NSEED / carry path). 0 = T62. t62/seg62.py = t61/seg61.py + T62 flag PS3 CPOS (coherent contradiction as positive seed evidence, design 055 §112): a body that
fails verify (not strict) but whose own edges contradict every static depth (con53 W2b map, gain 0..RHOMAX + neighbour range) on >= CPF
of its own px with a coherent growing residual velocity across lags (body_test with BVEL, see-through veto included) becomes a strict seed
(still needs NSEED linked strict frames, then the same carry / gates). PS3 CVR (veto relief): a strict body vetoed only because
its contradicting fraction is below BFRAC keeps its seed if it has >= CVN own contradicting px that move coherently (BVEL) with the fraction
bound relaxed to CVF (an object whose interior texture is uninformative / repetitive still contradicts on its own outline). 0 = T61. t61/seg61.py = t58/seg53.py + T61 flags (PS3 S1 / S1BV / S3 / S4; SB and S2 are set by the runner through seeds61): all 0 = NEW (V1w+W1+W2b when
configured as t59/evalrun59). Original docstring follows.
t58/seg53.py = t53c/seg53.py + T57 V1 flags (PS3 V1 add gate + seed ownership, V1U strict unknown, V1A anchor gate; 0 = T53n).
t49/seg51.py (seg48 + core51 chained flows + ref51 bodies; t48 notes:) t48/seg48.py (copy of t47/seg47.py; F from the core48 raw cache, bodies from ref48): SEGMENT logic on top of ref47 (no frame-by-frame decisions).
1. seeds = strict one-body movers (ref47.verify strict: one body, all windows, whole-window trajectory) per frame;
2. object = strict bodies linked over >= NSEED frames (rotation-warped overlap, gaps <= 2 frames);
3. anchor body (typical area, best edge vote) carried frame by frame forward and backward with appearance continuity;
4. segment START = onset estimated from the hinge test (motion starting at t0 on the forward lags) of the carried body in frames
   before the first seed (median of T[r] + t0 over frames with significant motion); END = stop estimated likewise on the backward lags
   after the last seed, or the end of the track (lost / out of view);
5. output = carried filled body on every tracked frame inside [START, END]."""
import os, sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t53/e51'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref48 as R8, ref51 as R9, core51 as C, con53 as CN
import seeds61 as SD
import bc63 as BC
BCP = BC.BCP
PS3 = dict(CONTRA=1, TRIM=1, CSTOP=1, OWNX=1, CEXT=1, CEAR=(0.4, 2.5), CECI=0.2, CEN=4, V1=0, V1U=1, V1A=1, W1=0, W1DBG=0, S1=0, S1BV=1, S3=0, S4=0, CPOS=0, CPF=0.35, CPA=20, CVR=0, CVN=40, CVF=0.05, BC=0, BCS3=1)   # t58 W1 carried-zone static removal; t53: contradiction seed veto, spill trim
PS = dict(OKN=0, NSEED=3, LINKGAP=2, AR=(0.6, 1.6), LABD=18.0, CIOU=0.4, HSIG=9.0, NONSET=6, MINPX=40, NSTILL=3, NDIR=6, OWIN=4, TSTART=0.0, STOPF=0, SZ=3.0, NSTOPF=2, LINKGAP2=0, LCOS=0.5, LDIR=0, BANC=0, BANS=3.0, BANK=0.3, BANIOU=0.5, OWNSEG=0, OWNSM=7, OWNSB=5, OWNSI=0.3, ANCH=0, ANCHF=0.5)


def warp_mask(clip, m, f, g):
    R, _ = clip.rel(f, g); Hm = M.KH @ R @ np.linalg.inv(M.KH)
    return cv2.warpPerspective(m.astype(np.uint8), Hm, (M.W, M.H), flags=cv2.INTER_NEAREST) > 0


def strong_main(clip, B, ob):
    """t51: nodes of the largest strongly linked chain (gap <= 3 frames, rotation-warped body dilated 7 px covers >= ANCHF of the
    smaller body); thin adjacency bands do not count as the same body"""
    par = {n: n for n in ob}
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    K7 = np.ones((7, 7), np.uint8)
    for (f, i) in ob:
        for (g, j) in ob:
            if 0 < g - f <= 3:
                w = cv2.dilate(warp_mask(clip, B[f][i]['body'], f, g).astype(np.uint8), K7) > 0
                if (w & B[g][j]['body']).sum() >= PS['ANCHF'] * min(B[f][i]['area'], B[g][j]['area']): par[find((f, i))] = find((g, j))
    gr = {}
    for n in ob: gr.setdefault(find(n), []).append(n)
    return max(gr.values(), key=lambda v: (len(set(f for f, _ in v)), len(v)))


def own_motion(F, body, Rd):
    """t51: motion test of a body on its own pixels only: band near the bordering mover (Rd) and the image border removed, ring
    without the mover; same window test as ref47.verify; returns (ok, info)"""
    bb = np.zeros_like(body); m = PS['OWNSB']; bb[m:-m, m:-m] = True
    own = body & ~Rd & bb
    if (own & F['tex']).sum() < PS['MINPX']: return False, 'no own textured px'
    rg = Q.ring_of(F, own) & ~Rd
    best = None
    for (lo, hi) in [(-8, 8), (-16, 16), (-30, 30)]:
        js = Q.js_of(F, lo, hi)
        if len(js) < 3: continue
        f = Q.gfit(F, own & F['tex'], js)
        if f is None: continue
        fr = Q.gfit(F, rg, js) if rg.sum() >= 15 else None
        if fr is None: grel = f['g']
        else:
            dv = np.array(f['v'] + [f['zoom']]) - np.array(fr['v'] + [fr['zoom']])
            span = f['g'] / max(np.hypot(*f['v']), abs(f['zoom']), 1e-9) if f['g'] > 0 else 0
            grel = float(max(np.hypot(dv[0], dv[1]), abs(dv[2])) * span)
        ok = bool(f['z'] >= Q.P2['VZ'] and f['g'] >= M.P['D0'] and f['agree'] >= Q.P2['VAGREE'] and f['dirr'] >= M.P['DIRR'] and grel >= max(M.P['D0'], M.P['RFRAC'] * f['g']))
        if best is None or (ok, f['z']) > best[:2]: best = (ok, f['z'], f'win{hi} z{f["z"]:.1f} g{f["g"]:.1f} grel{grel:.1f}')
    return (best[0], best[2]) if best else (False, 'no fit')


def _entry(b0, kind, R, res):
    ok, bf, ws, ex, rr = res
    dv = bf['dv'] if bf is not None and 'dv' in bf else np.zeros(3)
    return dict(kind=kind, src=b0.get('src'), body=R['body'], ok=ok, strict=ex['strict'], vw=ex['vote']['w'], va=ex['vote']['a'], dv=np.asarray(dv, float),
                z=bf['z'] if bf else 0.0, area=int(R['body'].sum()), tests=ex['tests'], m50=ex.get('m50'), bc=True, bcn=R['n'], bcring=rr, orig=b0['body'])


def _tj(res):
    ex = res[3]; tj = ex.get('traj'); v = ex['vote']
    wz = ' '.join(f"[{w['win'][1]} z{w['z']:.1f} g{w['g']:.0f} gr{w['grel']:.0f} se{w['gse']:.0f} ag{w['agree']:.2f} dr{w['dirr']:.2f}]" for w in res[2])
    return wz + f" vote {v['w']}/{v['a']} traj " + ('none' if tj is None else f"g{tj['g']:.1f} z{tj['z']:.1f} chi{tj['chi2r']:.1f} {tj.get('why')}")


def bc_s3(F, cl, lab, edge, f, log):
    """t63 BC for S3 clusters (appearance-change evidence, no verify): a cluster grows across segments whose outside moves with it
    (same check / rejection rules as seed bodies); then adjacent clusters merge on positive evidence (bc63.merge_ok)"""
    for k, c in enumerate(cl):
        if c['mask'].sum() < BCP['AMIN']: continue
        R = BC.check(F, lab, edge, c['mask'])
        if R is None or R['it'] == 0: continue
        if R['bad']: log(f"BC S3 {f}/{k} {int(c['mask'].sum())} -> {int(R['body'].sum())} rejected: {R['bad']}"); continue
        log(f"BC S3 {f}/{k} {int(c['mask'].sum())} -> {int(R['body'].sum())} it {R['it']} segs {R['n']}")
        c['mask'] = R['body']; ys, xs = np.nonzero(R['body']); c['c'] = (float(xs.mean()), float(ys.mean())); c['bc'] = True
    i = 0
    while i < len(cl):
        j = i + 1
        while j < len(cl):
            R = BC.merge_ok(F, lab, edge, cl[i]['mask'], cl[j]['mask'], log=lambda s_: log(f'S3 {f}/{i}+{j} ' + s_))
            if R is not None:
                ys, xs = np.nonzero(R['body']); cl[i] = dict(mask=R['body'], n=cl[i]['n'] + cl[j]['n'], c=(float(xs.mean()), float(ys.mean())), bc=True); cl.pop(j)
            else: j += 1
        i += 1


def bc_pass(F, bl, lab, edge, CS, f, log):
    """t63 BC: non-strict bodies with >= CONMIN contradiction px near them get the boundary-checked body (grown across segments whose
    outside moves with them); strict after verify (restricted ring) -> replaces the entry. Then pairs of the remaining ones merge on
    positive evidence (bc63.merge_ok) -> appended if strict."""
    con = SD.con_image(CS) & F['tex']; cand = []
    for i, b in enumerate(bl):
        if b['strict'] or b['area'] < BCP['AMIN']: continue
        if (con & (cv2.dilate(b['body'].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)).sum() < BCP['CONMIN']: continue
        cand.append(i)
    for i in cand:
        R = BC.check(F, lab, edge, bl[i]['body'])
        if R is None: continue
        if R['it'] == 0 and R['n']['a'] == 0: continue          # nothing learnt: no growth, no verified boundary
        if R['bad']: log(f"BC body {f}/{i} area {bl[i]['area']} -> {int(R['body'].sum())} rejected: {R['bad']}"); continue
        res = BC.verify_bc(F, R); e = _entry(bl[i], bl[i]['kind'] + '+bc', R, res)
        log(f"BC body {f}/{i} area {bl[i]['area']} -> {e['area']} it {R['it']} segs {R['n']} ring {res[4]} strict {e['strict']} tests {e['tests']} why {(e['m50'] or {}).get('why')} {_tj(res)}")
        if e['strict']: bl[i] = e
        else: bl[i]['bctry'] = R['body']
    rest = [i for i in cand if not bl[i]['strict']][:BCP.get('MMAX', 8)]
    used = set()
    for ii, i in enumerate(rest):
        for j in rest[ii + 1:]:
            if i in used or j in used: continue
            R = BC.merge_ok(F, lab, edge, bl[i]['body'], bl[j]['body'], log=lambda s_: log(f'{f}/{i}+{j} ' + s_))
            if R is None: continue
            res = BC.verify_bc(F, R); e = _entry(dict(src=bl[i].get('src'), body=bl[i]['body'] | bl[j]['body']), 'bcm', R, res)
            log(f"BC merged {f}/{i}+{j} area {e['area']} segs {R['n']} ring {res[4]} strict {e['strict']} tests {e['tests']} why {(e['m50'] or {}).get('why')} {_tj(res)}")
            if e['strict']: bl.append(e); used |= {i, j}


def run(clip, frames, cache, log=print, store=True):
    frames = sorted(frames); Fs = {}; B = {}; LZ = {}; CMs = {}; S3C = {}; S4C = {}
    def F_(f):
        if f not in Fs:
            Fs[f] = C.build_F(clip, f, cache, store)
            if len(Fs) > 12: Fs.pop(next(iter(Fs)))
        return Fs[f]
    if C.CX['CHAIN'] and cache:
        for f in frames: C.raw(clip, f, cache, store)   # all raws first: chains of later frames read them
    for f in frames:
        bl, lab, edge = R9.frame_bodies(F_(f)); B[f] = bl; LZ[f] = (lab, edge)
        if PS3['CONTRA'] or PS3['TRIM']: CMs[f] = CN.maps(clip, F_(f))
        # t58 W2: seeds are decided on the V2 flow maps (no free rotation fit on translating lags); everything else keeps CMs
        CS = CMs[f] if f in CMs else None
        if CN.CP['W2'] and PS3['CONTRA'] and (any(b['strict'] for b in bl) or PS3['S1']):
            if CN.CP['W2'] == 1: CS = CN.maps(clip, F_(f), v2=True)   # V2 flow + 0.45 deg sensor rotation error in tau
            else:
                # W2=2: a seed px contradicts only if it contradicts under BOTH rotation estimates (free per-lag fit AND measured sensor
                # rotation, no fit on translating lags); it is consistent if consistent under either (static unless obviously not)
                C2 = CN.maps(clip, F_(f), v2=True, v2rot=0.0); assert np.array_equal(C2['xs'], CS['xs']) and np.array_equal(C2['ys'], CS['ys'])
                CS = dict(CS); CS['con'] = CS['con'] & C2['con']; CS['cons'] = CS['cons'] | C2['cons']
        if PS3['S1'] and CS is not None:
            # t61 S1: clusters of W2b contradicting px propose seeds (same fill / verify / contra / NSEED / ban path as stage-1 seeds)
            Ff = F_(f); sds, _con = SD.con_seeds(Ff, CS, clip.img(f), Ff['regs'] + Ff['cand'])
            for sd in sds:
                SD.CUR['mv'] = sd['mv']
                try: body, _ = (R9.fill_body50 if R9.X9['ZSH'] else R8.fill_body)(Ff, lab, edge, sd['mask'], sd['fit'])
                finally: SD.CUR['mv'] = None
                if body is None: continue
                ok, bf, ws, ex = R9.verify(Ff, body)
                dv = bf['dv'] if bf is not None and 'dv' in bf else np.zeros(3)
                bl.append(dict(kind='s1' + sd['kind'], src='s1', body=body, ok=ok, strict=ex['strict'], vw=ex['vote']['w'], va=ex['vote']['a'], dv=np.asarray(dv, float),
                               z=bf['z'] if bf else 0.0, area=int(body.sum()), tests=ex['tests'], m50=ex.get('m50')))
                log(f"S1 seed {f} con px {int(sd['mv'].sum())} body {int(body.sum())} strict {ex['strict']} tests {ex['tests']} why {(ex.get('m50') or {}).get('why')}")
        if PS3['BC'] and CS is not None: bc_pass(F_(f), bl, lab, edge, CS, f, log)
        if PS3['S3'] or PS3['S4']:
            CMf = CMs.get(f, CS)
            if PS3['S3']:
                S3C[f] = SD.s3_clusters(clip, F_(f), CMf, f, log)
                if PS3['BC'] and PS3['BCS3'] and S3C[f]: bc_s3(F_(f), S3C[f], lab, edge, f, log)
            if PS3['S4']: S4C[f] = SD.s4_blobs(clip, F_(f), CMf, f, log)
        if PS3['CONTRA']:
            # t53: every region is background unless it OBVIOUSLY contradicts parallax (con53.body_test); a strict seed that does not
            # contradict is no evidence
            pre = {i: CN.body_test(None, CS, b['body'])[0] for i, b in enumerate(bl) if b['strict'] or PS3['OWNX']}
            K5 = np.ones((5, 5), np.uint8)
            for i, b in enumerate(bl):
                cpos = False
                if not b['strict']:
                    if not (PS3['CPOS'] and b['area'] >= PS3['CPA']): continue
                    cpos = True
                ex = None
                if PS3['OWNX']:
                    # t53 dev 1, ownership of a shared edge: pixels in the band shared with ANOTHER contradicting body of this frame
                    # are not evidence; each body is judged on its exclusive (other) edges
                    bd = cv2.dilate(b['body'].astype(np.uint8), K5) > 0
                    for j, b2 in enumerate(bl):
                        if j == i or not pre.get(j): continue
                        ov = bd & (cv2.dilate(b2['body'].astype(np.uint8), K5) > 0)
                        if ov.any(): ex = ov if ex is None else (ex | ov)
                if PS3['V1']:
                    # t57 V1: the seed is judged only on its OWN edges: no image-border band, no edge shared with a co-moving (or, V1U,
                    # untestable) neighbour zone - that neighbour may be the nearer side owning the occlusion edge
                    e57 = CN.seed_excl(CS, b['body'], LZ[f][0], bool(PS3['V1U']))
                    ex = e57 if ex is None else (ex | e57)
                if cpos:
                    # t62 CPOS: a non-strict body is a seed only if its own edges contradict coherently (BVEL) on >= CPF of its own px
                    CN.CP['BVEL'] = 1
                    try: mv, inf_ = CN.body_test(None, CS, b['body'], excl=ex)
                    finally: CN.CP['BVEL'] = 0
                    if mv and inf_.get('fcon', 0) >= PS3['CPF']:
                        b['strict'] = True; b['contra'] = True; b['cpos'] = True
                        log(f"CPOS seed {f}/{i} area {b['area']} fcon {inf_.get('fcon', 0):.2f} kind {b.get('kind')}")
                    continue
                mv, inf_ = CN.body_test(None, CS, b['body'], excl=ex)
                if mv and (b.get('src') == 's1' or b.get('bc')) and PS3['S1BV']:
                    # t61 S1: a contradiction-proposed body must also move COHERENTLY across lags (common growing residual velocity)
                    CN.CP['BVEL'] = 1
                    try: mv, inf_ = CN.body_test(None, CS, b['body'], excl=ex)
                    finally: CN.CP['BVEL'] = 0
                if not mv and PS3['CVR'] and str(inf_.get('why', '')).startswith('contradicting px') and inf_.get('ncon', 0) >= PS3['CVN']:
                    # t62 CVR: enough own contradicting px, coherent growing residual velocity, fraction bound relaxed to CVF
                    bf0 = CN.CP['BFRAC']; CN.CP['BVEL'] = 1; CN.CP['BFRAC'] = PS3['CVF']
                    try: mv2, inf2 = CN.body_test(None, CS, b['body'], excl=ex)
                    finally: CN.CP['BVEL'] = 0; CN.CP['BFRAC'] = bf0
                    if mv2: mv = True; b['cvr'] = True; log(f"CVR keep {f}/{i} area {b['area']} ncon {inf_.get('ncon')} fcon {inf_.get('fcon', 0):.2f}")
                b['contra'] = mv
                if not mv: b['strict'] = False; log(f"contra veto {f}/{i} area {b['area']}: {inf_.get('why')} fcon {inf_.get('fcon', 0):.2f}" + (' (shared edges excluded)' if ex is not None else ''))
    # 2. link strict bodies
    nodes = [(f, i) for f in frames for i, b in enumerate(B[f]) if b['strict'] or (PS['OKN'] > 0 and b['ok'])]   # t48 OKN: ok bodies on >= OKN linked frames seed too
    par = {n: n for n in nodes}
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    K = np.ones((15, 15), np.uint8)
    for (f, i) in nodes:
        for (g, j) in nodes:
            if 0 < g - f <= PS['LINKGAP'] + 1:
                if PS['LDIR']:
                    # t50 one-object rule: adjacent strict bodies moving in clearly opposite directions are different objects
                    a1, a2 = B[f][i]['dv'][:2], B[g][j]['dv'][:2]
                    if a1 @ a2 < -0.3 * np.linalg.norm(a1) * np.linalg.norm(a2): continue
                w = cv2.dilate(warp_mask(clip, B[f][i]['body'], f, g).astype(np.uint8), K) > 0
                if (w & B[g][j]['body']).sum() >= 10: par[find((f, i))] = find((g, j))
            elif PS['LINKGAP2'] and PS['LINKGAP'] + 1 < g - f <= PS['LINKGAP2'] + 1 and not (B[f][i].get('bc') or B[g][j].get('bc')):   # t63: BC bodies link over short gaps only
                # t49 rule 1: weak but steady motion adds up. Sparse strict frames of a small / far mover are linked across longer gaps
                # when they lie on the same path (warped overlap, kernel growing with the gap) AND their motion relative to the
                # background points the same way (cos >= LCOS): one consistent motion over many frames is evidence
                a1, a2 = B[f][i]['dv'][:2], B[g][j]['dv'][:2]
                if a1 @ a2 < PS['LCOS'] * np.linalg.norm(a1) * np.linalg.norm(a2) or not a1.any(): continue
                kk = 15 + 4 * (g - f); w = cv2.dilate(warp_mask(clip, B[f][i]['body'], f, g).astype(np.uint8), np.ones((kk, kk), np.uint8)) > 0
                if (w & B[g][j]['body']).sum() >= 10: par[find((f, i))] = find((g, j))
    groups = {}
    for n in nodes: groups.setdefault(find(n), []).append(n)
    objs = [sorted(v) for v in groups.values() if len(set(f for f, i in v if B[f][i]['strict'])) >= PS['NSEED'] or (PS['OKN'] > 0 and len(set(f for f, _ in v)) >= PS['OKN'])]
    log(f"strict bodies {len(nodes)}, objects {len(objs)}: " + str([(o[0][0], o[-1][0], len(o)) for o in objs]))
    def track_obj(oi, ob):
        if PS['ANCH']:
            # t51: the anchor comes from the largest STRONGLY linked chain of the object (a body linked only by adjacency
            # to the mover - its dilated warp overlaps it by a thin band - is not the same body and cannot anchor the object)
            obm = strong_main(clip, B, ob)
        else: obm = ob
        if PS3['BC'] and any(not B[f][i].get('bc') for f, i in obm):
            obm = [(f, i) for f, i in obm if not B[f][i].get('bc')]   # t63: BC bodies seed / link, the anchor stays a plain body when one exists
        areas = np.array([B[f][i]['area'] for f, i in obm]); med = np.median(areas)
        cand = [(B[f][i]['vw'] / max(B[f][i]['vw'] + B[f][i]['va'], 1), f, i) for f, i in obm if 0.5 * med <= B[f][i]['area'] <= 2 * med]
        _, fa, ia = max(cand)
        track = {fa: B[fa][ia]['body']}; info = {fa: 'anchor'}
        if PS3['V1'] and PS3['V1A'] and fa in CMs:
            # t57 V1A: zones of the anchor body other than its largest zone are 'added' to it: kept only on their own evidence
            lab0 = LZ[fa][0]; zz, cc = np.unique(lab0[track[fa] & (lab0 > 0)], return_counts=True)
            if len(zz) > 1:
                m0, nr = CN.add_gate(CMs[fa], track[fa], track[fa] & (lab0 == zz[np.argmax(cc)]), lab0, log=lambda s_, f=fa: log(f'{f} anchor ' + s_))
                if nr: track[fa] = m0
        for step in (1, -1):
            f = fa; prev = track[fa]; col = Q.mean_lab(clip.img(fa), prev); unk = []
            while True:
                g = f + step
                if g < frames[0] or g > frames[-1]:
                    for u_ in unk: track.pop(u_, None)
                    break
                lab, edge = LZ[g]
                m, wm, cinfo = (R9.carry50 if R9.X9['CARRYZ'] else Q.carry)(clip, f, g, prev, lab, edge)
                # a strict / ok seed body that overlaps strongly refines the outline (union of same-object bodies)
                for b in B[g]:
                    if (b['strict'] or (PS['OKN'] > 0 and b['ok'])) and Q.iou(b['body'], m) >= 0.5 and (m | b['body']).sum() <= 1.25 * m.sum(): m = R9.zfill(m | b['body'], lab) if R9.X9['CARRYZ'] else Q.closed_fill(m | b['body'])
                a0, a1 = prev.sum(), m.sum(); c1 = Q.mean_lab(clip.img(g), m)
                ar = a1 / max(a0, 1); cd = float(np.linalg.norm(c1 - col)); ci = Q.iou(m, wm)
                if PS3['V1'] and g in CMs:
                    # t57 V1 add gate (continuity decided on the ungated outline as in T53n): zones the carried outline does not cover join only
                    # on their own non-shared, non-border contradiction evidence
                    m, _nr = CN.add_gate(CMs[g], m, wm, lab, log=lambda s_, g=g: log(f'{g} ' + s_))
                if a1 < PS['MINPX'] or not (PS['AR'][0] <= ar <= PS['AR'][1]) or cd > PS['LABD'] or ci < PS['CIOU']:
                    ext = False
                    if PS3['CEXT'] and g in CMs and a1 >= PS['MINPX'] and PS3['CEAR'][0] <= ar <= PS3['CEAR'][1] and cd <= 2 * PS['LABD'] and ci >= PS3['CECI']:
                        # t53 dev 1: a carried outline that still OBVIOUSLY contradicts parallax keeps the track (a near box spinning /
                        # growing fast breaks the area / colour continuity limits, not the evidence)
                        m2, _nr = CN.trim(CMs[g], m, lab) if PS3['TRIM'] else (m, 0)
                        ext, _ci2 = CN.body_test(None, CMs[g], m2)
                        if ext: m = m2
                    if not ext and PS3['CEN'] and len(unk) < PS3['CEN'] and a1 >= PS['MINPX'] and PS3['CEAR'][0] <= ar <= PS3['CEAR'][1] and cd <= 2 * PS['LABD'] and ci >= PS3['CECI']:
                        # cannot tell (no contradiction, continuity kept): carried provisionally, kept only if a later frame contradicts
                        unk.append(g); track[g] = m; info[g] = f'unknown ar{ar:.2f} cd{cd:.1f}'; prev = m; f = g; continue
                    if not ext:
                        for u_ in unk: track.pop(u_, None); info[u_] = 'unknown tail dropped'
                        info[g] = f'lost ar{ar:.2f} cd{cd:.1f} ci{ci:.2f} a{a1}'; log(f'track lost at {g}: {info[g]} (unknown tail {len(unk)} dropped)'); break
                    info[g] = f'cext ar{ar:.2f} cd{cd:.1f} ci{ci:.2f}'; log(f'track kept by contradiction at {g}: {info[g]}' + (f' (unknown {unk} kept)' if unk else '')); unk = []
                else: unk = []
                track[g] = m; info[g] = f'ar{ar:.2f} cd{cd:.1f} ci{ci:.2f}'
                prev = m; f = g; col = 0.8 * col + 0.2 * c1
        seeds = sorted(set(f for f, _ in ob)); s0, s1 = seeds[0], seeds[-1]
        # 4. onset from evidence: every carried frame before the first seed estimates the onset time from its own forward lags
        # (hinge: still until t0, then moving; t0 scanned; kept if the hinge beats 'still' clearly); onset = median estimate
        ons = []; hl = {}
        for r in [f for f in sorted(track) if f <= s0][::-1]:
            h = Q.hinge(F_(r), track[r], 1)
            if h is None: continue
            hl[r] = (h['t0'], round(h['dstill'], 1))
            if h['dstill'] >= PS['HSIG']: ons.append(clip.T[r] + h['t0'])
            if len(ons) >= PS['NONSET'] and h['t0'] > 0.6: break
        t_on = float(np.median(ons)) if ons else None
        # stop from evidence: the carried body confidently still (growth upper bound < D0 over the centred window) for NSTILL frames
        offs = []; stl = {}; run_ = []
        for r in [f for f in sorted(track) if f >= s1]:
            if PS['STOPF']:
                # t49: stop = the carried body shows no motion evidence on its FORWARD lags (the centred window still contains the
                # motion before the stop); unknown motion cannot extend a segment
                bm = Q.body_motion(F_(r), track[r], 1, 16)
                still = bm is None or bm['grel'] < M.P['D0'] or bm['z'] < PS['SZ']
                if still and PS3['CSTOP'] and r in CMs:
                    # t53: a stop needs the outline to stop contradicting parallax too (motion beyond parallax = still moving)
                    cmv, _ci = CN.body_test(None, CMs[r], track[r])
                    if cmv: still = False
                if bm is None: bm = dict(g=0, gse=0, grel=0)
                stl[r] = (round(bm['g'], 1), round(bm['gse'], 1), round(bm['grel'], 1), still)
                run_ = run_ + [r] if still else []
                if len(run_) >= PS['NSTOPF']: offs = [clip.T[run_[0]]]; break
                continue
            bm = Q.body_motion(F_(r), track[r], -16, 16)
            if bm is None: continue
            still = bm['g'] + 2 * bm['gse'] < M.P['D0'] and bm['grel'] + 2 * bm['gse'] < M.P['D0']
            stl[r] = (round(bm['g'], 1), round(bm['gse'], 1), round(bm['grel'], 1), still)
            run_ = run_ + [r] if still else []
            if len(run_) >= PS['NSTILL']: offs = [clip.T[run_[0]]]; break
        t_off = offs[0] - 0.01 if offs else None
        start = min([f for f in track if t_on is not None and clip.T[f] >= t_on - 0.03] + [s0])
        end = max([f for f in track if t_off is None or clip.T[f] <= t_off + 0.03])
        log(f"object {oi}: seeds {s0}-{s1} anchor {fa} track {min(track)}-{max(track)} onset {t_on} ({len(ons)} estimates {np.round(sorted(ons), 2).tolist()}) stop {t_off} -> "
            f"segment {start}-{end}")
        ban = None
        if PS['BANC']:
            # t50 user rule (c): the outline has not translated for BANS s (rotation-compensated centroid stays within BANK x size of
            # the same spot) while the segment keeps reporting motion (spin in place) -> ban that spot, stop reporting from there
            fs = [f for f in sorted(track) if start <= f <= end]
            for f in fs:
                if clip.T[f] - clip.T[fs[0]] < PS['BANS'] - 0.03: continue
                gs = [g for g in fs if clip.T[f] - PS['BANS'] - 0.03 <= clip.T[g] <= clip.T[f]]
                sz = np.sqrt(np.median([track[g].sum() for g in gs])); ok = True
                for g in gs:
                    w_ = warp_mask(clip, track[g], g, f); yy, xx = np.nonzero(w_); y2, x2 = np.nonzero(track[f])
                    if not len(yy) or np.hypot(xx.mean() - x2.mean(), yy.mean() - y2.mean()) > PS['BANK'] * sz: ok = False; break
                if ok:
                    ban = dict(f=f, spot=track[f].copy(), col=Q.mean_lab(clip.img(f), track[f])); end = f
                    log(f"object {oi}: BAN spot at {f} (no translation {PS['BANS']} s, spin in place) -> segment end {end}"); break
        if PS3['TRIM']:
            # t53 spill trim: border zones whose own edges stay static where the object's motion would move them -> background
            ntr = 0
            for f in sorted(track):
                if f in CMs and start - 2 <= f <= end + 2:
                    m2, nr = CN.trim(CMs[f], track[f], LZ[f][0], log=lambda s, f=f: log(f"{f} " + s))
                    if nr: track[f] = m2; ntr += 1
            if ntr: log(f"object {oi}: trimmed {ntr} frames")
        if PS3['W1']:
            # t58 W1: carried zones removed on positive static evidence of their own edges (every output frame)
            # positive evidence must repeat: a frame's static zones are removed only if the same image spot (rotation-warped, 7 px slack) was
            # also judged static on an adjacent frame (f-1 or f+1); a single-frame verdict is not enough (T58 dev: box faces at s233 2586/2588)
            nw1 = 0; cand = {}
            for f in sorted(track):
                if f in CMs and start - 2 <= f <= end + 2:
                    m2, nr, rz = CN.carried_static(CMs[f], track[f], LZ[f][0], log=lambda s, f=f: log(f"{f} " + s), dbg=bool(PS3['W1DBG']))
                    if nr: cand[f] = (m2, rz)
            K7 = np.ones((7, 7), np.uint8)
            for f, (m2, rz) in cand.items():
                okc = False
                for g in (f - 1, f + 1):
                    if g in cand:
                        w = cv2.dilate(warp_mask(clip, cand[g][1], g, f).astype(np.uint8), K7) > 0
                        if (rz & w).sum() >= 0.3 * rz.sum(): okc = True; break
                if okc: track[f] = m2; nw1 += 1; log(f"{f} W1 removed {int(rz.sum())} static zone px (confirmed on an adjacent frame)")
                elif PS3['W1DBG']: log(f"{f} W1 not confirmed on an adjacent frame -> kept")
            if nw1: log(f"object {oi}: W1 removed static zones on {nw1} frames")
        return dict(nodes=ob, track=track, ban=ban, info=info, seeds=seeds, start=start, end=end, t_on=t_on, t_off=t_off, ons=ons, offs=offs,
                       hinge=hl, still=stl)
    res = {oi: track_obj(oi, ob) for oi, ob in enumerate(objs)}
    if PS['OWNSEG']:
        # t51 object-level ownership (user principle): motion seen on a shared / occlusion edge belongs to the body whose OTHER edges
        # move; a seed body that borders a mover (another object's carried outline, or this object's own outline when the seed is
        # not that outline) is re-tested on its OWN edges only (band near the mover and the image border removed, ring without the
        # mover); no own motion -> no evidence: the seed is dropped (it can neither be a mover nor join one). Objects re-tracked.
        drop = set()
        for oi, o in res.items():
            for (f, i) in o['nodes']:
                b = B[f][i]['body']; R = np.zeros_like(b)
                for oj, o2 in res.items():
                    # another object's outline counts as a mover only inside its own segment
                    if oj != oi and f in o2['track'] and o2['start'] <= f <= o2['end']: R |= o2['track'][f]
                if Q.iou(b, R) >= PS['OWNSI'] or (b & R).sum() >= 0.5 * b.sum(): continue   # same body as that outline, not a neighbour
                if f in o['track'] and Q.iou(b, o['track'][f]) < PS['OWNSI']: R |= o['track'][f] & ~b
                if not R.any(): continue
                Rd = cv2.dilate(R.astype(np.uint8), np.ones((2 * PS['OWNSM'] + 1,) * 2, np.uint8)) > 0
                if not (Rd & b).any(): continue
                ok, why = own_motion(F_(f), b, Rd)
                log(f"ownseg object {oi} seed {f}/{i} area {int(b.sum())} borders a mover: own-edge test {'PASS' if ok else 'FAIL'} {why}")
                if not ok: drop.add((f, i))
        if drop:
            new = {}
            for oi, o in res.items():
                ob = [n for n in o['nodes'] if n not in drop]
                if len(set(f for f, _ in ob)) < PS['NSEED']: log(f"ownseg: object {oi} dropped (no own evidence left)"); continue
                new[oi] = o if len(ob) == len(o['nodes']) else track_obj(oi, ob)
            res = new
    if PS['BANC']:
        # a banned spot stays banned while it shows no change (same place, same colour): other segments on it are cut there
        bans = [(oi, o['ban']) for oi, o in res.items() if o.get('ban')]
        for oi, o in res.items():
            for bj, bn in bans:
                if bj == oi: continue
                for f in [f for f in sorted(o['track']) if o['start'] <= f <= o['end'] and f > bn['f']]:
                    sp = warp_mask(clip, bn['spot'], bn['f'], f)
                    if Q.iou(o['track'][f], sp) >= PS['BANIOU'] and np.linalg.norm(Q.mean_lab(clip.img(f), o['track'][f]) - bn['col']) <= PS['LABD']:
                        if f <= o['start']: o['end'] = o['start'] - 1
                        else: o['end'] = f - 1
                        log(f"object {oi}: on banned spot of object {bj} at {f} -> end {o['end']}"); break
    if PS3['S3'] or PS3['S4']:
        res = SD.add_tracks(clip, frames, res, S3C if PS3['S3'] else {}, S4C if PS3['S4'] else {}, log)
    return res, B
