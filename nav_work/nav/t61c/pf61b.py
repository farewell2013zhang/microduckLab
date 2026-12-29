"""t61b/pf61b.py: T61b post-filter of the S3 / S4 objects of a T61 ALL run (design 055 §108). Main (seed + carry) objects are untouched.
Every S3 cluster frame and every S4 detection frame is re-judged with general tests; each test answers 'evidence of an object', or a
named reason why the change is explained by the static scene / cannot be told (unknown is never evidence):
  RR  local re-registration (F1 / F2): the robot's rotation estimate errs by up to ~2 x p95 = min(2 + 0.5 x rotation_deg, 9) px (measured on
      dev twin s280 / s281, estimated vs true pose: p95 0.8 px at < 1 deg up to 4.9 px at > 6 deg; T61's window J was 1..4 px). The textured
      ring around the region (static surroundings) is registered between frame r and the rotation-warped evidence frame k within that bound
      (masked SSD); the region's correspondence is then re-tested at the ring's shift with a small window (corr61b, the T61 test otherwise).
      Px whose static search region leaves frame k are UNKNOWN (was out of view): a region mostly unknown -> 'out of view' (F1).
      A region whose change px mostly find a correspondence after re-registration -> 'pose error' (F1 / F2).
  LT  light / see-through (F4 / F5): the remaining change px are compared with frame k at the registered position; a change that is a
      brightness change of the SAME surface (I_r = g I_k + c, one gain g in [GLO, GHI] and one white offset c for all three channels:
      shadow = darker same chroma, highlight = added white light) with the texture underneath still in place -> 'light change'. On an
      region the per-px gains must agree (one light change), see light_test.
  PX  parallax disocclusion (F3): with camera translation, the ring's per-px best inverse depth (epipolar search) gives the parallax
      difference DP between the nearest and farthest surroundings over the evidence lag; a region that lies on the far side of a near
      surface edge (on the side given by the camera motion: along +(u_near - u_far)), and is no wider along the epipolar direction than DP
      + the registration error + 2 px -> 'disocclusion' (unknown, not evidence).
  VD  S4 view dependence (F4): an S4 hold that ends (the blob stops corresponding under the static warp) before S4HOLD while the camera
      translated >= VDT -> the blob slid / faded with the camera's motion -> 'view dependent'. A landed object stays pinned. With a still
      camera persistence is not evidence against a highlight: then only LT decides (no extra pass).
S3 objects keep their surviving cluster frames if >= S3NSEED of them lie within S3SPAN frames (T61 rule), gaps <= 2 filled from the track.
Usage: pf61b.py SET TAG [TAG ...]  (SET fresh59 | sim | yard61 | dP | dY; env PF = comma list of tests to switch on, default RR,LT,PX,VD;
env OUT = output dir) -> OUT/<chunk>.pkl (ALL-run format, S3 / S4 objects filtered) + OUT/judge_<tag>.jsonl."""
import sys, os, glob, pickle, json, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61b')
import common61b as C
import numpy as np, cv2
import corr61b as CB
M = C.M; H, W = C.H, C.W
PP = dict(BK0=2.0, BK1=0.5, BMAX=9, BW0=0.8, BW1=0.4, BWMAX=6, RRGAIN=0.7, RRES=25.0, RR=21, RIN=7, RTEX=6.0, RMIN=40, JR=1, UNK=0.5, CHG=0.25, CHGMIN=10,
          GLO=0.3, GHI=3.0, CLO=-40.0, CHI=160.0, LTP=8.0, LFR=0.6, KEEPFR=0.5, LIQR=0.25, CIQR=25.0, VDR=2.0, PXT=0.003, PXD=1.0, VDT=0.01, S3NSEED=3, S3SPAN=6, S4HOLD=3.0)
TESTS = set(os.environ.get('PF', 'RR,LT,PX,VD').split(','))
K3 = np.ones((3, 3), np.uint8)
LIGHTPX = dict(m=None)   # per-px light flags of the last light_test call


def blur(im): return cv2.blur(im.astype(np.float32), (3, 3))


def rot_H(clip, r, k):
    Rk, tk = clip.rel(r, k); return M.KH @ Rk @ np.linalg.inv(M.KH), Rk, tk


def rereg(clip, r, k, m):
    """ring shift (dx, dy) of frame k (rotation-warped into r) vs r within the pose-error bound; returns (off, J, info)"""
    Hm, Rk, tk = rot_H(clip, r, k)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Rk) - 1) / 2, -1, 1))))
    B = int(np.ceil(min(PP['BK0'] + PP['BK1'] * ang, PP['BMAX'])))
    ir = blur(clip.img(r)); ik = cv2.warpPerspective(blur(clip.img(k)), Hm, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(-999, -999, -999))
    g = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY); gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8
    ring = (cv2.dilate(m.astype(np.uint8), np.ones((2 * PP['RR'] + 1,) * 2, np.uint8)) > 0) & ~(cv2.dilate(m.astype(np.uint8), np.ones((PP['RIN'],) * 2, np.uint8)) > 0)
    ring &= gm >= PP['RTEX']
    info = dict(ang=round(ang, 2), B=B, nring=int(ring.sum()))
    if ring.sum() < PP['RMIN']:
        info['why'] = 'ring untextured'; return (0.0, 0.0), B, info
    ys, xs = np.nonzero(ring); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    T = ir[y0:y1, x0:x1]; Mk = np.repeat(ring[y0:y1, x0:x1, None], 3, 2).astype(np.float32)
    ikp = cv2.copyMakeBorder(ik, B, B, B, B, cv2.BORDER_CONSTANT, value=(-999, -999, -999))
    S = ikp[y0:y1 + 2 * B, x0:x1 + 2 * B]
    bad = (S[..., 0] < -500).astype(np.float32); S = np.where(S < -500, 0, S).astype(np.float32)
    res = cv2.matchTemplate(S, T, cv2.TM_SQDIFF, mask=Mk)
    badc = cv2.matchTemplate(bad, np.zeros_like(T[..., 0]) + 1, cv2.TM_CCORR, mask=Mk[..., 0])   # ring px falling outside k at each shift
    res = np.where(badc > 0.2 * ring.sum(), np.inf, res / max(ring.sum(), 1))
    if not np.isfinite(res).any():
        info['why'] = 'ring out of view'; return (0.0, 0.0), B, info
    dy, dx = np.unravel_index(np.argmin(res), res.shape); dx -= B; dy -= B
    info.update(dx=int(dx), dy=int(dy), rres=round(float(np.sqrt(res.min() / 3)), 1), r0=round(float(np.sqrt(res[B, B] / 3)) if np.isfinite(res[B, B]) else -1, 1))
    return (float(dx), float(dy)), PP['JR'], info


def corr_px(clip, r, k, xs, ys, off, J):
    if not len(xs) or not (0 <= k < clip.n): z = np.zeros(len(xs), bool); return z, z, ~z, {}
    outs = [CB.corr_off(clip, r, k, xs[i:i + 8000], ys[i:i + 8000], off, J) for i in range(0, len(xs), 8000)]
    info = outs[0][3]
    for q in ('best', 'brho'):
        if q in info: info[q] = np.concatenate([o[3][q] for o in outs])
    return tuple(np.concatenate([o[q] for o in outs]) for q in range(3)) + (info,)


def light_test(clip, r, k, xs, ys, off):
    """brightness change of the same surface? Per changed px: multiplicative (y = g x, one gain for the 3 channels: shadow / shading / AO /
    exposure) or additive white (y = x + c: highlight); clipped channels (>= 250) only bound the residual one-sidedly. The region is a light
    change if >= LFR of its px are explained (gains need not agree: partial coverage). Returns (is_light, info)"""
    Hm, _, _ = rot_H(clip, r, k); LIGHTPX['m'] = None
    p = Hm @ np.stack([xs, ys, np.ones_like(xs)]).astype(np.float64); qx = (p[0] / p[2] + off[0]).astype(np.float32); qy = (p[1] / p[2] + off[1]).astype(np.float32)
    ok = (qx >= 1) & (qx <= W - 2) & (qy >= 1) & (qy <= H - 2)
    if ok.sum() < 8: return None, dict(why='light untestable')
    ir = blur(clip.img(r)); ik = blur(clip.img(k))
    y = ir[ys[ok].astype(int), xs[ok].astype(int)]; x = cv2.remap(ik, qx[ok][:, None], qy[ok][:, None], cv2.INTER_LINEAR)[:, 0]
    cl = (x >= 250) | (y >= 250); w = (~cl).astype(np.float32) + 1e-3
    def res(pred):
        d = y - pred
        d = np.where(x >= 250, np.minimum(d, 0), d)   # x clipped: the true x (and prediction) may be higher -> only y below pred counts
        d = np.where(y >= 250, np.maximum(d, 0), d)   # y clipped: the true y may be higher -> only y above pred counts
        return np.abs(d).max(1)
    g = np.clip((w * x * y).sum(1) / np.maximum((w * x * x).sum(1), 1e-6), PP['GLO'], PP['GHI']); rg = res(g[:, None] * x)
    c = np.clip((w * (y - x)).sum(1) / w.sum(1), PP['CLO'], PP['CHI']); rc = res(x + c[:, None])
    um = rg <= rc; ex = np.where(um, rg, rc) <= PP['LTP']
    def iqr(v): return float(np.percentile(v, 75) - np.percentile(v, 25)) if len(v) >= 4 else 0.0
    lg = np.log(g[ex & um]); dk = lg[lg < -0.05]; br = lg[lg > 0.05]; ca = c[ex & ~um]
    coh = True   # gains need not agree: partial shadow coverage / penumbra px have any gain between the full shadow gain and 1
    fr = float(ex.mean())
    LP = np.zeros(len(xs), bool); LP[np.nonzero(ok)[0][ex]] = True; LIGHTPX['m'] = LP
    return bool(fr >= PP['LFR'] and coh), dict(lfr=round(fr, 2), giqr=round(max(iqr(dk), iqr(br)), 2), ciqr=round(iqr(ca), 1), gmed=round(float(np.exp(np.median(lg))) if len(lg) else 0, 2), nmul=int((ex & um).sum()), nadd=int((ex & ~um).sum()))


def disocc_test(clip, r, k, m, off, J):
    """parallax disocclusion next to a near surface edge? returns (is_disocc, info)"""
    Rk, tk = clip.rel(r, k)
    if np.linalg.norm(tk) < PP['PXT']: return False, dict(px='no translation')
    ring = (cv2.dilate(m.astype(np.uint8), np.ones((2 * PP['RR'] + 1,) * 2, np.uint8)) > 0) & ~m
    g = cv2.cvtColor(blur(clip.img(r)), cv2.COLOR_BGR2GRAY); gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8
    ys, xs = np.nonzero(ring & (gm >= PP['RTEX']))
    if len(xs) < 20: return False, dict(px='ring untextured')
    if len(xs) > 600: s = np.linspace(0, len(xs) - 1, 600).astype(int); xs, ys = xs[s], ys[s]
    a, f, u, info = corr_px(clip, r, k, xs, ys, off, J)
    if a.sum() < 15: return False, dict(px='ring unmatched')
    e = np.array(info['rdir']); Tz = info['Tz']; rho = info['brho'][a]; xa, ya = xs[a].astype(float), ys[a].astype(float)
    vx = e[0] - xa * e[2]; vy = e[1] - ya * e[2]; den = np.maximum(1 + rho * Tz, 0.05)
    ux, uy = rho * vx / den, rho * vy / den          # parallax displacement r -> k of each matched ring px
    by, bx = np.nonzero(m); cx, cy = bx.mean(), by.mean()
    ed = np.array([e[0] - cx * e[2], e[1] - cy * e[2]]); el = np.linalg.norm(ed)
    if el < 1e-9: return False, dict(px='no epipolar direction')
    d = ed / el; plen = ux * d[0] + uy * d[1]
    lo, hi = np.percentile(plen, 5), np.percentile(plen, 95); DP = float(hi - lo)
    ext = float((bx * d[0] + by * d[1]).max() - (bx * d[0] + by * d[1]).min() + 1)
    near = plen >= lo + 0.75 * DP
    side = float(((cx - xa[near].mean()) * d[0] + (cy - ya[near].mean()) * d[1])) if near.any() else 0.0
    inf = dict(DP=round(DP, 1), ext=round(ext, 1), side=round(side, 1))
    return bool(DP >= PP['PXD'] and ext <= DP + J + 2 and side > 0), inf


def judge(clip, r, m, before, after=(), need_both=False):
    """re-judge one region (bool mask) at frame r. before / after = evidence lags (frames). S3: before (r-1, r-2), after (r+1, r+2): change =
    no correspondence in either before frame (fail in one) and the same after. S4: before (r-4, r-8) both fail (need_both). Returns
    (keep, reason, info)."""
    ys, xs = np.nonzero(m); n = len(xs); info = dict(n=n)
    if n == 0: return False, 'empty', info
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (_, _), (bw, bh), _ = cv2.minAreaRect(max(cs, key=cv2.contourArea)); info['thin'] = int(min(bw, bh) <= 6 or max(bw, bh) >= 3 * max(min(bw, bh), 1))
    info['border'] = int(xs.min() < 8 or ys.min() < 8 or xs.max() > W - 9 or ys.max() > H - 9)
    xs = xs.astype(np.float32); ys = ys.astype(np.float32)
    def change(lags, rr):
        mt = np.zeros(n, bool); fl = np.zeros(n, bool); fl_all = np.ones(n, bool); unk = np.ones(n, bool); offs = {}
        for k in lags:
            if 'RR' in TESTS and rr:
                # static hypothesis with the pose-error bound: (a) a window of +-B px (B ~ p95 of the measured rotation error at this rotation),
                # (b) OR the ring's own registration shift (up to BMAX) with a small window; a px matching under either is explained
                off, J, ri = rereg(clip, r, k, m); Bw = int(np.clip(np.round(PP['BW0'] + PP['BW1'] * ri['ang']), 1, PP['BWMAX']))
                a, f, u, ci = corr_px(clip, r, k, xs, ys, (0.0, 0.0), Bw); ri['Bw'] = Bw
                if 'dx' in ri and (off[0] or off[1]) and ri['rres'] < PP['RRES'] and 0 <= ri['r0'] and ri['rres'] < PP['RRGAIN'] * ri['r0']:
                    a2, f2, u2, _ = corr_px(clip, r, k, xs, ys, off, J); a = a | a2; f = f & f2; u = u & ~a
            else:
                off, J, ri = (0.0, 0.0), 1, {}
                a, f, u, ci = corr_px(clip, r, k, xs, ys, off, J)
            mt |= a; fl |= f; fl_all &= f; unk &= u; offs[k] = (off, J, ri)
        ch = (fl_all if need_both else fl) & ~mt
        return ch, unk & ~mt, offs
    ch0, _, _ = change(before, False)
    if after: c2, _, _ = change(after, False); ch0 &= c2
    ch, unk, offs = change(before, True)
    if after:
        c2, u2, o2 = change(after, True); ch &= c2; unk |= u2; offs.update(o2)
    info.update(chg0=int(ch0.sum()), chg=int(ch.sum()), unk=int(unk.sum()), rr={int(k - r): v[2] for k, v in offs.items()})
    if 'RR' in TESTS:
        if unk.sum() >= PP['UNK'] * n and ch.sum() < PP['CHG'] * n: return False, 'out of view (unknown)', info
        if ch.sum() < max(PP['CHGMIN'], PP['CHG'] * ch0.sum()): return False, 'pose error (corresponds after re-registration)', info
    k0 = before[-1]; off, J, _ = offs.get(k0, ((0.0, 0.0), 3, {}))
    if 'LT' in TESTS:
        sel = ch if ch.sum() >= 8 else np.ones(n, bool)
        isl, li = light_test(clip, r, k0, xs[sel], ys[sel], off); info.update(li)
        if isl: return False, 'light change (same surface, gain/offset)', info
        # pixel trimming: changed px explained as a light change of the same surface (e.g. the mover's own moving shadow edge) are not
        # object px; the region is rebuilt from the remaining change px (5x5 close + fill, T61 body rule)
        if ch.sum() >= 8 and LIGHTPX['m'] is not None and len(LIGHTPX['m']) == int(sel.sum()):
            keep = np.zeros((H, W), bool); ii = np.nonzero(sel)[0][~LIGHTPX['m']]; keep[ys[ii].astype(int), xs[ii].astype(int)] = True
            info['ntrim'] = int(ch.sum() - keep.sum())
            if keep.sum() < PP['CHGMIN']: return False, 'light change (same surface, gain/offset)', info
            if info['ntrim'] > 0:
                import ref51 as R9
                info['mask'] = R9.closed_fill(cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0) & m
    if 'PX' in TESTS:
        isd, pi = disocc_test(clip, r, k0, m, off, J); info.update(pi)
        if isd: return False, 'parallax disocclusion', info
    return True, 'kept', info


def s3_filter(clip, oi, tr, J):
    kept = []; trim = {}; j0 = len(J)
    for f in sorted(tr):
        if f - 2 < 0 or f + 2 >= clip.n: continue
        ok, why, inf = judge(clip, f, tr[f], (f - 1, f - 2), (f + 1, f + 2))
        msk = inf.pop('mask', None)
        J.append(dict(tag=clip.tag, obj=oi, src='S3', f=f, keep=ok, why=why, info=inf))
        if ok: kept.append(f); trim[f] = msk if msk is not None else tr[f]
    good = [f for f in kept if len([g for g in kept if f <= g < f + PP['S3SPAN']]) >= PP['S3NSEED']]
    if not good: return {}
    # object level: most judged frames explained as static scene / light -> the survivors are noise of the same static cause
    if len(kept) < PP['KEEPFR'] * max(len(J) - j0, 1): return {}
    keep = set()
    for f in kept:
        if any(abs(f - g) < PP['S3SPAN'] for g in good): keep.add(f)
    ks = sorted(keep); out = {f: trim[f] for f in ks}
    for a, b in zip(ks[:-1], ks[1:]):
        if 1 < b - a <= 3:
            for g in range(a + 1, b):
                if g in tr: out[g] = tr[g]
    return out


def s4_filter(clip, oi, tr, J, chunk_end):
    f0 = min(tr)
    ok, why, inf = judge(clip, f0, tr[f0], (f0 - 4, f0 - 8), (), need_both=True); inf.pop('mask', None)
    if ok and 'VD' in TESTS:
        fe = max(tr); full = clip.T[fe] - clip.T[f0] >= PP['S4HOLD'] - 0.07 or fe >= chunk_end - 1
        mv = max(np.linalg.norm(clip.rel(f0, g)[1]) for g in range(f0, min(fe + 2, clip.n)))
        inf.update(hold=round(float(clip.T[fe] - clip.T[f0]), 2), tmove=round(float(mv), 3))
        rot = max(np.degrees(np.arccos(np.clip((np.trace(clip.rel(f0, g)[0]) - 1) / 2, -1, 1))) for g in range(f0, min(fe + 2, clip.n)))
        inf['rmove'] = round(float(rot), 1)
        if not full and (mv >= PP['VDT'] or rot >= PP['VDR']): ok, why = False, 'view dependent (hold ended while the camera moved)'
    J.append(dict(tag=clip.tag, obj=oi, src='S4', f=f0, keep=ok, why=why, info=inf))
    return tr if ok else {}


def main():
    st, tags = sys.argv[1], sys.argv[2:]
    out = os.environ['OUT']; os.makedirs(out, exist_ok=True)
    for tag in tags:
        clip = C.clip_of(st, tag); Jl = []; t0 = time.time(); nreg = 0
        for fn in C.chunk_files(st, tag)[:int(os.environ.get('NCHUNK', 10 ** 6))]:
            A = pickle.load(open(fn, 'rb')); src = C.objsrc(A)
            tracks = {}
            for f, v in A['frames'].items():
                for oi, p in v:
                    if oi in src: tracks.setdefault(oi, {})[f] = C.up(p)
            newtr = {}
            for oi, tr in tracks.items():
                nreg += len(tr)
                newtr[oi] = s3_filter(clip, oi, tr, Jl) if src[oi] == 'S3' else s4_filter(clip, oi, tr, Jl, A['b'])
            fr = {}
            for f, v in A['frames'].items():
                fr[f] = [(oi, p) for oi, p in v if oi not in src or f in newtr[oi]]
            B = dict(A); B['frames'] = fr; B['pf61b'] = sorted(TESTS)
            pickle.dump(B, open(f'{out}/{os.path.basename(fn)}', 'wb'))
        with open(f'{out}/judge_{tag}.jsonl', 'w') as fh:
            for j in Jl: fh.write(json.dumps(j) + '\n')
        dt = time.time() - t0
        print(f'{tag} regions {nreg} judged {len(Jl)} kept {sum(j["keep"] for j in Jl)} time {dt:.0f} s frames {clip.n}', flush=True)
        with open(f'{out}/time_{tag}.txt', 'w') as fh: fh.write(f'{dt:.2f} {nreg} {len(Jl)}\n')


if __name__ == '__main__':
    main()
