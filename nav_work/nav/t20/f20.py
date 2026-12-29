"""t20/f20.py: T20 per-offer feature log (FEAT20=1 in trk_r20): for every net frame where the trust module offers a lock
(ACQ chain or SHOLD memory, TR.forced), the offered blob's evidence and scene context. Logging only (rows unchanged)."""
import json, math, numpy as np
import vpy, trust13d


def offer_feats(TR, no, scs, rgb, rot2, i):
    f = TR.forced
    m = (np.asarray(no['mask']) > 0).astype(np.uint8)
    lab, st, ce = vpy.components(np.ascontiguousarray(m), True)
    nl = len(st); l4 = lab[::4, ::4]
    cu, cv = f[1], f[2]
    lb = int(lab[min(lab.shape[0] - 1, int(cv)), min(lab.shape[1] - 1, int(cu))])
    if lb == 0:   # nearest component centroid
        d = [(math.hypot(ce[l][0] - cu, ce[l][1] - cv), l) for l in range(1, nl)]; lb = min(d)[1] if d else 0
    es = []
    for l in range(1, nl):
        s = l4 == l
        if s.any(): es.append((float(scs[s].mean()), l, int(s.sum())))
    es.sort(reverse=True)
    e = w = None; npx = 0
    if lb > 0:
        s = l4 == lb; npx = int(s.sum())
        if npx: e = float(scs[s].mean()); w = float((scs[s] >= 4.0).mean())
    bg = scs[~(l4 > 0)] if (l4 > 0).any() else scs.ravel()
    g = [float(np.percentile(bg, q)) for q in (50, 75, 90, 95)]
    other = [x[0] for x in es if x[1] != lb]
    ch = None
    if f[0] == 'chain':
        for c in TR.chains:
            if c['seen'] and abs(c['cu'] - cu) < 1e-6 and abs(c['cv'] - cv) < 1e-6:
                ch = [c['hits'], round(c['trv'], 1), round(math.hypot(c['fu'], c['fv']), 2), c.get('ns', 0)]
    me = None
    if TR.mem is not None:
        mm = TR.mem['mask']; ys, xs = np.nonzero(mm); sc = None
        if TR.mem['L'] is not None and lb > 0:
            sl = (lab == lb)[::2, ::2]
            if sl.sum() >= 3: sc = trust13d.app_score(TR.mem['L'], rgb, sl)
        dist = math.hypot(xs.mean() - cu, ys.mean() - cv) if len(xs) else None
        ov = float(((lab == lb) & (mm > 0)).sum()) / max(1, int((lab == lb).sum())) if lb > 0 else 0.0
        me = [TR.life - TR.mem['left'], None if sc is None else round(sc, 2), None if dist is None else round(dist, 1), round(ov, 2)]
    return dict(i=i, k=f[0], rot=round(rot2, 2), e=None if e is None else round(e, 2), w=None if w is None else round(w, 3), npx=npx,
                g=[round(x, 2) for x in g], nb=nl - 1, oth=[round(x, 2) for x in other[:3]], ch=ch, me=me, fs=None if f[3] is None else round(f[3], 2))


def blob_es(no, scs):
    """net blobs at quarter res: label map l4, list of (label, e mean, n4)"""
    m = (np.asarray(no['mask']) > 0).astype(np.uint8)
    lab, st, ce = vpy.components(np.ascontiguousarray(m), True)
    l4 = lab[::4, ::4]; out = []
    for l in range(1, len(st)):
        s = l4 == l; n = int(s.sum())
        if n: out.append((l, float(scs[s].mean()), n))
    return lab, l4, out


class TurnKeep:
    """T20 part A (TKD / TKM, default off). On a fast-turn net frame (camera turned > TH deg in one of the last 2 frames)
    a static blob can break the epipolar geometry because of the camera step's rotation error, but that error lifts the
    whole scene: a blob's epi evidence then counts only when it STANDS OUT (dominance): e >= D x max(e of every other net
    blob with >= 3 quarter-res px, p90 of the non-blob pixels). Non-dominant blobs give the ACQ chain / ban test nothing
    (their score pixels read 0 there). TKM: a blob that looks like the remembered trusted target (SHOLD memory: overlap of
    the memory mask dilated by R px >= 0.3 or centroid within R px, appearance LLR >= SMIN; no table = cannot tell = no)
    is exempt: the target trusted before the turn can be re-acquired during it.
    Post (trust earning of the current lock) P: n = unchanged (raw score), c = cannot tell (no score) unless the lock's
    blob is dominant / exempt, z = its pixels read 0 unless dominant / exempt, g = no score at all while turning (TRG)."""
    def __init__(self, tkd, tkm):
        a = tkd.split(':'); self.d = float(a[0]); self.p = a[1] if len(a) > 1 else 'n'; self.th = float(a[2]) if len(a) > 2 else 5.0
        self.m = tkm not in ('0', '', None)
        if self.m:
            b = tkm.split(':'); self.smin = float(b[0]); self.r = float(b[1]) if len(b) > 1 else 40.0
        self.n = dict(turn=0, nondom=0, dom=0, exempt=0, post_c=0)

    def pre(self, TR, no, scs, rgb, rot2):
        self.ok = None; self.lab = None
        if no is None or scs is None or rot2 <= self.th:
            self.turn = False; return scs
        self.turn = True; self.n['turn'] += 1
        lab, l4, es = blob_es(no, scs)
        bgm = ~(l4 > 0)
        g90 = float(np.percentile(scs[bgm], 90)) if bgm.any() else 0.0
        big = [x for x in es if x[2] >= 3]
        ok = set()
        for l, e, n in es:
            oth = max([x[1] for x in big if x[0] != l], default=0.0)
            if e >= self.d * max(oth, g90) and e > 0: ok.add(l); self.n['dom'] += 1
            elif self.m and self._mem_like(TR, lab, l, rgb): ok.add(l); self.n['exempt'] += 1
            else: self.n['nondom'] += 1
        out = scs.copy()
        for l, e, n in es:
            if l not in ok: out[l4 == l] = 0.0
        self.ok = ok; self.lab = lab; self.l4 = l4
        return out

    def _mem_like(self, TR, lab, l, rgb):
        mem = getattr(TR, 'mem', None)
        if mem is None or mem.get('L') is None: return False
        sel = lab == l; mm = mem['mask'] > 0
        if not mm.any(): return False
        ys, xs = np.nonzero(sel); my, mx = np.nonzero(mm)
        near = math.hypot(xs.mean() - mx.mean(), ys.mean() - my.mean()) <= self.r
        if not near:
            md = trust13d.dil(mm.astype(np.uint8), int(2 * self.r) | 1) > 0
            near = float((sel & md).sum()) / max(1, int(sel.sum())) >= 0.3
        if not near: return False
        sl = sel[::2, ::2]
        if sl.sum() < 3: return False
        return trust13d.app_score(mem['L'], rgb, sl) >= self.smin

    def post(self, trk, scs, scs_pre):
        if not self.turn or scs is None or self.p == 'n': return scs
        if self.p == 'g': return None
        om = trk.object_mask
        if om is None or self.lab is None: return scs
        ls = set(np.unique(self.lab[om > 0]).tolist()) - {0}
        if ls & self.ok: return scs
        if self.p == 'c': self.n['post_c'] += 1; return None
        return scs_pre   # 'z': non-dominant pixels read 0
