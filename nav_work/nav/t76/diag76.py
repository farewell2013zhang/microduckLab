"""t76/diag76.py SET TAG [TAG ...]: outline-change audit of the hold's moving() test (user rule 2026-12-31: a centre shift while regions are
added to / removed from the object is most likely an outline error, not motion; measure motion only on the part matched in both frames).
Runs hold76.main unchanged (same env IN / OUT / HP / HLOG as the real run, output to a scratch dir) with two wrappers:
- PC.reldisp additionally computes the matched-part shift dm = the shift maximising the overlap of the two masks (static-registered, as in
  reldisp), searched within R of the centroid shift; outline change = area ratio outside [1/ARB, ARB] or shape IoU after the centroid shift < IOUB.
- moving() decides twice: with centroid shifts (as T72 / T76) and with dm on the outline-changed pairs. Every call that is True with centroids
  and has an outline-changed pair is logged to DIAGLOG (jsonl) with the caller (sta = T72 STA anchor motion, anchor = an_mov, loop = held frame),
  the shifts and whether the decision flips (True -> False with dm)."""
import sys, os, json, numpy as np, cv2
sys.argv = [sys.argv[0]] + sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hold76 as HM
PC = HM.PC; ARB = float(os.environ.get('ARB', 1.25)); IOUB = float(os.environ.get('IOUB', 0.6)); RS = int(os.environ.get('RS', 12))
LOG = open(os.environ['DIAGLOG'], 'a'); EXTRA = {}
_orig = PC.reldisp


def matched_shift(wa, mb, d):
    ys, xs = np.nonzero(wa | mb)
    if not len(xs): return d
    y0, y1, x0, x1 = max(ys.min() - RS - 2, 0), ys.max() + RS + 3, max(xs.min() - RS - 2, 0), xs.max() + RS + 3
    a = wa[y0:y1, x0:x1].astype(np.float32); b = mb[y0:y1, x0:x1].astype(np.float32)
    Fa, Fb = np.fft.rfft2(a), np.fft.rfft2(b); cc = np.fft.irfft2(Fb * np.conj(Fa), s=a.shape)   # cc[s] = sum_x a(x) b(x + s)
    hh, ww = a.shape; cx, cy = int(round(d[0])), int(round(d[1])); best = (-1, d)
    for sy in range(cy - RS, cy + RS + 1):
        for sx in range(cx - RS, cx + RS + 1):
            v = cc[sy % hh, sx % ww]
            if v > best[0] + 1e-6 or (abs(v - best[0]) <= 1e-6 and np.hypot(sx - d[0], sy - d[1]) < np.hypot(best[1][0] - d[0], best[1][1] - d[1])):
                best = (v, np.array([sx, sy], float))
    return best[1]


def reldisp_w(clip, a, ma, b, mb, cache):
    q = _orig(clip, a, ma, b, mb, cache)
    if q is None or (a, b, 'x') in cache: return q
    d, iou, ar = q; oc = not (1 / ARB <= ar <= ARB) or iou < IOUB; dm = d
    if oc:
        Hm, _, _ = PC.rot_H(clip, b, a); off, J, ri = PC.rereg(clip, b, a, mb)
        if not ('dx' in ri and (off[0] or off[1]) and ri['rres'] < PC.PP['RRES'] and 0 <= ri['r0'] and ri['rres'] < PC.PP['RRGAIN'] * ri['r0']): off = (0.0, 0.0)
        W_, H_ = mb.shape[1], mb.shape[0]
        wa = cv2.warpPerspective(ma.astype(np.uint8), Hm, (W_, H_), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        wa = cv2.warpAffine(wa.astype(np.uint8), np.float32([[1, 0, -off[0]], [0, 1, -off[1]]]), (W_, H_), flags=cv2.INTER_NEAREST) > 0
        dm = matched_shift(wa, mb, d)
    cache[(a, b, 'x')] = (oc, dm, iou, ar); return q


def moving_w(clip, TRK, S, g, dirn, cache):
    r = _mov(clip, TRK, S, g, dirn, cache)
    if not r: return r
    Ds = []
    for L in (2, 4, 8):
        h = g - dirn * L
        if h in TRK and (h, g) in cache and cache[(h, g)] is not None and (h, g, 'x') in cache: Ds.append((L, h) + cache[(h, g, 'x')] + (cache[(h, g)][0],))
    if not any(x[2] for x in Ds): return r
    fr = sys._getframe(1); ln = fr.f_lineno; who = 'sta' if ln < 990 else 'anchor' if ln < 1050 else 'loop'
    loc = fr.f_locals; tag = EXTRA.get('tag')
    # decision with the matched-part shift on the outline-changed pairs
    Lm, hm = Ds[-1][0], Ds[-1][1]; Dm = Ds[-1][3] if Ds[-1][2] else Ds[-1][6]; n1 = float(np.linalg.norm(Dm))
    grm = bool(HM.HP['GRM'] and S is not None and hm in S and g in S and abs(np.log(S[g] / S[hm])) >= HM.HP['MGS'])
    if grm: r2 = True
    elif n1 < HM.HP['MVT']: r2 = False
    elif len(Ds) == 1: r2 = True
    else:
        D0 = Ds[0][3] if Ds[0][2] else Ds[0][6]; n0 = float(np.linalg.norm(D0))
        r2 = bool(n1 >= HM.HP['GR'] * n0 and (n0 < 0.5 or float(D0 @ Dm) / (n0 * n1) >= HM.HP['MCOS']))
    LOG.write(json.dumps(dict(tag=tag, who=who, obj=int(loc.get('oi', -1)), f0=int(loc.get('f0', -1)), dir=int(dirn), g=int(g), flip=bool(not r2), grm=grm,
        pairs=[dict(L=x[0], h=int(x[1]), oc=bool(x[2]), d=[round(float(v), 2) for v in x[6]], dm=[round(float(v), 2) for v in x[3]], iou=round(x[4], 3), ar=round(x[5], 3)) for x in Ds])) + '\n')
    LOG.flush(); return r


_mov = HM.moving; HM.moving = moving_w; PC.reldisp = reldisp_w
_clip_of = HM.C.clip_of
def clip_of_w(st, tag): EXTRA['tag'] = tag; return _clip_of(st, tag)
HM.C.clip_of = clip_of_w
HM.main()
