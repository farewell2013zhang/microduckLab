"""Detector v4 (design 029d sections 5a/5b; review logs/iteration_029_detector_review.md).

Question: is this outline explained between frames t-1 and t? If not: roughly where (which stretch of
the outline, inside or outside) and what kind. It does not produce a corrected outline (the search
does).

What it uses: only sensors.Inputs (images, camera intrinsics, kinematic camera pose with declared
error). Truth is used outside the check only, to draw the white true outline and the scores.

Evidence, all independent of the outline being checked unless stated:
  camera   the background's motion, fitted on the two images (kinematics only as a loose prior)
  flow     dense optical flow t -> t-1 and t-1 -> t (DIS). Where each pixel came from, against where the
           background's motion and the object's motion say it came from. Error per pixel from the
           local texture (structure tensor), measured on the background of this frame pair.
           Forward-backward disagreement (occlusion) weighs a pixel down by the posterior that its
           flow is valid at all.
  object   the object's motion: several starting points (flow inside the outline, centroid shift,
           the background's motion), each refined (translation, affine), best by BIC. This is the one
           piece fitted on the outline's own pixels.
  edges    the outline must lie on a real edge of this frame: across each stretch, the brightness
           profile is a step (an edge) or only a constant or a ramp (no edge, or light changing), BIC.
  shadow   the whole outline, and each 'left out' piece: darker floor with the floor's own texture
           and colour mix (floor memory) vs an object's own appearance, BIC; reported as 'consistent
           with a shadow' (no caster is claimed).

Counting: neighbouring pixels are not independent; the independent-sample area is measured from the
autocorrelation of the residuals (photometric and flow separately). Picking the best stretch of the
outline among all start/length choices costs ln(number of choices) - the description of which stretch.

  python debug/design_029/object_check_v4.py world:frame [...]   -> debug/design_029/v4/*.png
  python debug/design_029/object_check_v4.py --truth-all world   -> false alarms on every frame pair
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frame_size import HEIGHT as IMG_H, WIDTH as IMG_W  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import object_check_v1 as V1  # noqa: E402
import object_check_v2 as V2  # noqa: E402
from sensors import Inputs  # noqa: E402

OUT = Path(__file__).parent / 'v4'
H_, W_ = IMG_H, IMG_W


# ---------------------------------------------------------------- geometry of the background motion

def bg_source(d, k, P, R):
    """For every pixel of frame k: where it was in frame k-1 if it is still background. The floor
    plane (z = 0) where the pixel's ray meets it, a point at infinity (rotation only) elsewhere."""
    K = d['K']
    v, u = np.mgrid[0:H_, 0:W_].astype(np.float64)
    x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    ray = np.stack([x, -y, -np.ones_like(x)], -1) @ R.T
    Rp, cp = d['cam_mat'][k - 1], d['cam_pos'][k - 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (0.0 - P[2]) / ray[..., 2]
        pc = (P + ray * t[..., None] - cp) @ Rp
        on_floor = (t > 0) & (pc[..., 2] < 0)
        pd = ray @ Rp
        sx = np.where(on_floor, K[0, 2] + K[0, 0] * pc[..., 0] / -pc[..., 2], K[0, 2] + K[0, 0] * pd[..., 0] / -pd[..., 2])
        sy = np.where(on_floor, K[1, 2] - K[1, 1] * pc[..., 1] / -pc[..., 2], K[1, 2] - K[1, 1] * pd[..., 1] / -pd[..., 2])
    return sx, sy


def grey(img):
    return cv2.cvtColor(np.asarray(img, np.uint8), cv2.COLOR_RGB2GRAY)


def flows(prev, cur):
    """Dense flow both ways. Returns where each pixel of cur came from in prev, and the
    forward-backward disagreement (px)."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    g0, g1 = grey(prev), grey(cur)
    fb = dis.calc(g1, g0, None)  # cur(x) ~ prev(x + fb(x))
    ff = dis.calc(g0, g1, None)  # prev(y) ~ cur(y + ff(y))
    v, u = np.mgrid[0:H_, 0:W_].astype(np.float32)
    sx, sy = u + fb[..., 0], v + fb[..., 1]
    back = cv2.remap(ff, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    err = np.hypot(sx + back[..., 0] - u, sy + back[..., 1] - v)
    return sx, sy, err


def texture(cur, scale):
    """Smallest eigenvalue of the structure tensor over a window of the flow's patch scale."""
    g = grey(cur).astype(np.float32)
    ix, iy = cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8
    a, b, c = (cv2.GaussianBlur(z, (0, 0), scale) for z in (ix * ix, ix * iy, iy * iy))
    return 0.5 * (a + c - np.sqrt((a - c) ** 2 + 4 * b * b))


def independent_area(res, ok):
    """Area (px) of one independent sample: sum of the residual's normalised autocorrelation over lags
    where it is positive (variance of a sum of n correlated values = n var sum(rho))."""
    z = np.where(ok, res - res[ok].mean(), 0.0).astype(np.float64)
    m = ok.astype(np.float64)
    F = np.fft.rfft2(z, s=(2 * H_, 2 * W_))
    M = np.fft.rfft2(m, s=(2 * H_, 2 * W_))
    ac = np.fft.irfft2(F * np.conj(F), s=(2 * H_, 2 * W_))
    cnt = np.fft.irfft2(M * np.conj(M), s=(2 * H_, 2 * W_))
    rho = ac / np.maximum(cnt, 1) / max(ac[0, 0] / max(cnt[0, 0], 1), 1e-9)
    r = 12  # lags examined: the autocorrelation of these residuals has fallen to noise well within this
    win = np.concatenate([rho[:r + 1], rho[-r:]], 0)
    win = np.concatenate([win[:, :r + 1], win[:, -r:]], 1)
    return float(max(1.0, win[win > 0].sum()))


# ---------------------------------------------------------------- the check

def measure(d, k, mask_prev, mask_cur):
    cur = d['noisy'][k].astype(np.float32)
    prev = d['noisy'][k - 1].astype(np.float32)
    P, R, _ = V1.fit_camera(d, k, mask_prev | mask_cur)
    bsx, bsy = bg_source(d, k, P, R)
    bgpred = cv2.remap(prev, bsx.astype(np.float32), bsy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    seen = bgpred[..., 0] >= 0
    rb = cur - bgpred
    # pixel noise of a two-frame difference, from the background (robust)
    sigma = float(np.median(np.abs(rb[seen]))) / 0.6745 / math.sqrt(2)
    outside = ~cv2.dilate((mask_prev | mask_cur).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    A_ph = independent_area(rb.mean(2), seen & outside)
    # flow
    fsx, fsy, fberr = flows(d['noisy'][k - 1], d['noisy'][k])
    lam = texture(cur, 4.0)  # DIS medium: 8 px patches -> window sigma 4
    rbx, rby = fsx - bsx, fsy - bsy
    okf = seen & outside & np.isfinite(fberr)
    # flow error vs texture, measured on this frame's background: robust spread per texture decile
    q = np.quantile(lam[okf], np.linspace(0, 1, 11))
    sig_f = np.zeros_like(lam)
    centers, spreads = [], []
    for i in range(10):
        sel = okf & (lam >= q[i]) & (lam <= q[i + 1])
        r = np.concatenate([rbx[sel], rby[sel]])
        s = float(np.median(np.abs(r - np.median(r)))) / 0.6745 if r.size > 50 else np.nan
        centers.append(float(np.median(lam[sel])) if sel.any() else np.nan)
        spreads.append(s)
    centers, spreads = np.array(centers), np.array(spreads)
    good = np.isfinite(centers) & np.isfinite(spreads)
    sig_f = np.interp(lam, centers[good], spreads[good])
    sig_f = np.maximum(sig_f, 1e-3)
    A_fl = independent_area(rbx, okf)
    # forward-backward: posterior that a pixel's flow is valid. Valid: the disagreement is two flow
    # errors, |e| ~ Rayleigh(2 sig_f); occluded: uniform over the image diagonal.
    e = np.nan_to_num(fberr, nan=1e6)
    s2 = 2 * sig_f ** 2
    p_valid = (e / s2) * np.exp(-e ** 2 / (2 * s2))
    p_occ = 1.0 / math.hypot(H_, W_)
    w_fb = p_valid / (p_valid + p_occ)
    # object motion: several starts, translation then affine, best by BIC on photometric residuals
    W = object_motion(prev, cur, mask_prev, mask_cur, sigma, A_ph, fsx, fsy, bsx, bsy)
    v, u = np.mgrid[0:H_, 0:W_].astype(np.float64)
    Wi = np.linalg.inv(W)
    den = Wi[2, 0] * u + Wi[2, 1] * v + Wi[2, 2]
    osx, osy = (Wi[0, 0] * u + Wi[0, 1] * v + Wi[0, 2]) / den, (Wi[1, 0] * u + Wi[1, 1] * v + Wi[1, 2]) / den
    # per-pixel flow log LR: object's motion vs background's motion
    d_o = (fsx - osx) ** 2 + (fsy - osy) ** 2
    d_b = rbx ** 2 + rby ** 2
    llr = np.where(np.isfinite(fberr) & seen, w_fb * (d_b - d_o) / (2 * sig_f ** 2), 0.0)
    rim = V2.rim_width(cur, mask_cur, sigma)
    return dict(cur=cur, prev=prev, P=P, R=R, bsx=bsx, bsy=bsy, sigma=sigma, A_ph=A_ph, A_fl=A_fl, fsx=fsx, fsy=fsy,
                sig_f=sig_f, w_fb=w_fb, W=W, osx=osx, osy=osy, llr=llr, rim=rim, lam=lam, flow_noise=(centers, spreads))


def object_motion(prev, cur, mask_prev, mask_cur, sigma, A_ph, fsx, fsy, bsx, bsy):
    g0, g1 = grey(prev), grey(cur)
    g0, g1 = g0.astype(np.float32), g1.astype(np.float32)
    ys, xs = np.nonzero(mask_cur)
    yp, xp = np.nonzero(mask_prev)
    v, u = np.mgrid[0:H_, 0:W_]
    inside = mask_cur
    starts = []
    fl = np.stack([(fsx - u)[inside], (fsy - v)[inside]], 1)
    fl = fl[np.isfinite(fl).all(1)]
    if len(fl):
        starts.append(np.median(fl, 0))  # where the inside pixels came from: their flow
    starts.append(np.array([xp.mean() - xs.mean(), yp.mean() - ys.mean()]))  # centroid shift
    starts.append(np.array([float(np.median((bsx - u)[inside])), float(np.median((bsy - v)[inside]))]))  # background's
    n_eff = max(mask_cur.sum() * 3 / A_ph, 2)
    best = None
    m8 = mask_cur.astype(np.uint8)
    for s0 in starts:
        Wc = np.float32([[1, 0, s0[0]], [0, 1, s0[1]]])  # cur -> prev
        for kind, kp in ((cv2.MOTION_TRANSLATION, 2), (cv2.MOTION_AFFINE, 6)):
            try:
                _, Wc = cv2.findTransformECC(g1, g0, Wc.copy(), kind, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), m8, 5)
            except cv2.error:
                break
            pred = cv2.warpAffine(prev, Wc, (W_, H_), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=-1)
            ok = mask_cur & (pred[..., 0] >= 0)
            if ok.sum() < 10:
                continue
            sse = float(((cur - pred) ** 2)[ok].sum()) * mask_cur.sum() / ok.sum()
            cost = sse / (2 * 2 * sigma ** 2) / A_ph + 0.5 * kp * math.log(n_eff)
            if best is None or cost < best[0]:
                best = (cost, np.vstack([Wc, [0, 0, 1]]).astype(np.float64))
    if best is None:
        return np.eye(3)
    return np.linalg.inv(best[1])  # prev -> cur


def outline_segments(mask, seg_len):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    seed = np.zeros(mask.shape, np.int32)
    loops, pts_of = [], {}
    n = 0
    for c in cs:
        pts = c[:, 0]
        m = max(1, int(round(len(pts) / seg_len)))
        ids = []
        for i in range(m):
            n += 1
            sel = pts[i * len(pts) // m:(i + 1) * len(pts) // m]
            seed[sel[:, 1], sel[:, 0]] = n
            pts_of[n] = (sel, c[:, 0])
            ids.append(n)
        loops.append(ids)
    _, near = cv2.distanceTransformWithLabels((seed == 0).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(near.max() + 1, np.int32)
    ys, xs = np.nonzero(seed)
    lut[near[ys, xs]] = seed[ys, xs]
    dout = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    din = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    return lut[near], loops, pts_of, dout, din


def best_runs(vals, loop):
    """Disjoint stretches of a closed outline with positive net evidence. Naming a stretch costs
    ln(L^2) (its start and its length among L segments): the price of looking at all of them."""
    L = len(loop)
    cost = math.log(max(L * L, 1))
    taken, found = set(), []
    while True:
        best = None
        for s in range(L):
            if loop[s] in taken:
                continue
            tot = 0.0
            for length in range(1, L + 1):
                sg = loop[(s + length - 1) % L]
                if sg in taken:
                    break
                tot += vals[sg]
                if best is None or tot - cost > best[0]:
                    best = (tot - cost, s, length)
        if best is None or best[0] <= 0:
            return found
        members = [loop[(best[1] + j) % L] for j in range(best[2])]
        taken.update(members)
        found.append((best[0], members))


def edge_evidence(cur, sigma, A_ph, pts, all_pts, rim):
    """For one stretch of outline: log Bayes factor 'no edge here' (constant, or a brightness ramp)
    against 'a step edge at the outline' (blurred by the measured rim), BIC. > 0: no edge."""
    g = cur.mean(2).astype(np.float32)
    # normals from the outline's own direction
    idx = {tuple(p): i for i, p in enumerate(map(tuple, all_pts))}
    N = len(all_pts)
    offs = np.arange(-(rim + 4), rim + 5, dtype=np.float32)
    prof = []
    for p in pts:
        i = idx.get(tuple(p))
        if i is None:
            continue
        a, b = all_pts[(i - 3) % N], all_pts[(i + 3) % N]
        t = (b - a).astype(np.float32)
        if np.hypot(*t) < 1e-3:
            continue
        t /= np.hypot(*t)
        nrm = np.array([t[1], -t[0]], np.float32)
        xs = (p[0] + offs * nrm[0])[None].astype(np.float32)
        ys = (p[1] + offs * nrm[1])[None].astype(np.float32)
        prof.append(cv2.remap(g, xs, ys, cv2.INTER_LINEAR)[0])
    if len(prof) < 3:
        return 0.0
    prof = np.array(prof)
    mean = prof.mean(0)
    n_pts = len(prof)
    var = (sigma ** 2 / 3) / max(n_pts / math.sqrt(A_ph), 1)  # grey of 3 channels; points along the outline ~ independent per sqrt(A) px
    sgm = max(rim / 2.0, 0.5)
    from statistics import NormalDist
    Phi = np.array([NormalDist().cdf(o / sgm) for o in offs])
    def fit(cols):
        X = np.stack(cols, 1)
        c, *_ = np.linalg.lstsq(X, mean, rcond=None)
        r = mean - X @ c
        return float((r ** 2).sum()) / (2 * var), X.shape[1]
    one = np.ones_like(offs)
    m0 = fit([one])
    m2 = fit([one, offs])
    m1 = fit([one, Phi])
    m12 = fit([one, offs, Phi])  # an edge on a ramp is still an edge
    n_s = len(offs)
    bic = lambda m: m[0] + 0.5 * m[1] * math.log(n_s)
    no_edge = min(bic(m0), bic(m2))
    edge = min(bic(m1), bic(m12))
    return edge - no_edge  # > 0: the outline here does not lie on an edge


def classify_piece(ms, piece, side):
    """Flow-based model comparison on a piece: background's motion, object's motion, or a motion of its
    own (a free translation, 2 parameters). Returns the winner."""
    w = ms['w_fb'][piece]
    s2 = 2 * ms['sig_f'][piece] ** 2
    fx, fy = ms['fsx'][piece], ms['fsy'][piece]
    ok = np.isfinite(fx) & np.isfinite(fy)
    if ok.sum() < 5:
        return None
    w, s2, fx, fy = w[ok], s2[ok], fx[ok], fy[ok]
    v, u = np.nonzero(piece)
    v, u = v[ok], u[ok]
    def ll(px, py):
        return float((-w * ((fx - px) ** 2 + (fy - py) ** 2) / s2).sum()) / ms['A_fl']
    l_b = ll(ms['bsx'][piece][ok], ms['bsy'][piece][ok])
    l_o = ll(ms['osx'][piece][ok], ms['osy'][piece][ok])
    # own translation: weighted mean displacement
    dx = float((w * (fx - u) / s2).sum() / max((w / s2).sum(), 1e-9))
    dy = float((w * (fy - v) / s2).sum() / max((w / s2).sum(), 1e-9))
    n_eff = max(ok.sum() / ms['A_fl'], 2)
    l_own = ll(u + dx, v + dy) - math.log(n_eff)  # 2 params: 1/2 ln n each
    return max((('bg', l_b), ('obj', l_o), ('own', l_own)), key=lambda t: t[1])[0]


def shadow_bf(cur, mem, n_mem, region, sigma, A_ph):
    """log BF darker floor (memory x rho, rho < 1 and smooth, one factor for all channels) vs an object's
    own smooth appearance with a free colour mix. Same as v2 but counted with the measured A."""
    ok = region & np.isfinite(mem[..., 0])
    n = int(ok.sum())
    if n < 20:
        return None
    I, F = cur[ok], np.maximum(mem[ok], 1.0)
    rho_img = np.zeros(cur.shape[:2], np.float32)
    rho_img[ok] = I.mean(1) / F.mean(1)
    wgt = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 2.0)
    rho = np.clip((cv2.GaussianBlur(rho_img, (0, 0), 2.0) / np.maximum(wgt, 1e-6))[ok], 0.0, 1.0)
    A = np.stack([cv2.GaussianBlur(np.where(ok, cur[..., c], 0).astype(np.float32), (0, 0), 2.0) / np.maximum(wgt, 1e-6) for c in range(3)], -1)[ok]
    vS = sigma ** 2 + sigma ** 2 * math.pi / (2 * max(n_mem, 1)) * rho[:, None] ** 2
    vO = sigma ** 2
    ll_fit = float((-0.5 * (I - F * rho[:, None]) ** 2 / vS - 0.5 * np.log(vS)).sum() - (-0.5 * (I - A) ** 2 / vO - 0.5 * math.log(vO)).sum()) / A_ph
    chroma = lambda X: (X[:, :2] + 1) / (X.sum(1, keepdims=True) + 3)
    s_c = sigma / max(float(I.sum(1).mean()), 1.0) / math.sqrt(max(1.0, n / A_ph))
    var_c = 2 * s_c ** 2 + 0.005 ** 2
    ll_c = float(-0.5 * ((chroma(I).mean(0) - chroma(F).mean(0)) ** 2).sum() / var_c - math.log(2 * math.pi * var_c) + math.log(0.25))
    return ll_fit + ll_c


def check(d, k, mask_prev, mask_cur, mem=None, n_mem=0):
    ms = measure(d, k, mask_prev, mask_cur)
    seg_len = max(2, int(round(math.sqrt(ms['A_fl']))))
    lab, loops, pts_of, dout, din = outline_segments(mask_cur, seg_len)
    r0, r1 = ms['rim'], ms['rim'] + seg_len
    bands = {'outside': (~mask_cur) & (dout > r0) & (dout <= r1), 'inside': mask_cur & (din > r0) & (din <= r1)}
    findings = []
    # motion along the outline
    for side, sign in (('outside', 1.0), ('inside', -1.0)):
        vals = {sg: sign * float(ms['llr'][bands[side] & (lab == sg)].sum()) / ms['A_fl'] for loop in loops for sg in loop}
        for loop in loops:
            for gain, members in best_runs(vals, loop):
                piece = bands[side] & np.isin(lab, members)
                if piece.sum() == 0:
                    continue
                win = classify_piece(ms, piece, side)
                if side == 'outside':
                    kind = {'obj': 'left out: moves with it', 'own': 'another motion here', 'bg': None}.get(win)
                    if kind == 'left out: moves with it' and mem is not None:
                        bf = shadow_bf(ms['cur'], mem, n_mem, piece, ms['sigma'], ms['A_ph'])
                        if bf is not None and bf > 0:
                            kind = 'consistent with a shadow'
                else:
                    kind = {'bg': 'taken in: stays with background', 'own': 'another motion here', 'obj': None}.get(win)
                if kind:
                    findings.append(dict(kind=kind, side=side, gain=gain, px=piece, n=int(piece.sum()), segs=len(members)))
    # the outline on real edges
    vals = {sg: edge_evidence(ms['cur'], ms['sigma'], ms['A_ph'], pts_of[sg][0], pts_of[sg][1], ms['rim']) for loop in loops for sg in loop}
    for loop in loops:
        for gain, members in best_runs(vals, loop):
            pts = np.concatenate([pts_of[m][0] for m in members])
            findings.append(dict(kind='outline not on an edge', side='on', gain=gain, pts=pts, n=len(pts), segs=len(members)))
    whole = None
    if mem is not None:
        whole = shadow_bf(ms['cur'], mem, n_mem, mask_cur, ms['sigma'], ms['A_ph'])
    return ms, findings, whole


# ---------------------------------------------------------------- drawing

FILL = {'left out: moves with it': (255, 255, 0), 'taken in: stays with background': (0, 140, 255),
        'consistent with a shadow': (128, 128, 128)}
LEGEND = ['white line: true outline (scoring only)   magenta line: the outline being checked',
          'cyan: left out, moves with it   orange: taken in, stays with background',
          'black/white stripes: another motion here   thick green: outline not on an edge   grey: consistent with a shadow']


def panel(d, k, mask, findings, whole, truth, title, size=360):
    img = cv2.cvtColor(np.asarray(d['noisy'][k]), cv2.COLOR_RGB2BGR).copy()
    o = img.copy()
    stripes = ((np.add.outer(np.arange(H_), np.arange(W_)) // 3) % 2).astype(bool)
    for f in findings:
        if 'px' in f:
            if f['kind'] == 'another motion here':
                o[f['px'] & stripes] = (255, 255, 255)
                o[f['px'] & ~stripes] = (0, 0, 0)
            else:
                o[f['px']] = FILL[f['kind']]
    img = cv2.addWeighted(o, 0.7, img, 0.3, 0)
    for m, col in ((truth, (255, 255, 255)), (mask, (255, 0, 255))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, col, 1)
    ys, xs = np.nonzero(truth | mask)
    half = int(max(np.ptp(ys), np.ptp(xs)) * 0.8) + 30
    cy, cx = int(ys.mean()), int(xs.mean())
    y0, x0 = max(0, cy - half), max(0, cx - half)
    crop = img[y0:min(H_, cy + half), x0:min(W_, cx + half)]
    s = size / max(crop.shape[:2])  # one scale for both axes: no stretching
    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
    for f in findings:
        if f['kind'] == 'outline not on an edge':
            for p in f['pts']:
                cv2.circle(crop, (int((p[0] - x0 + 0.5) * s), int((p[1] - y0 + 0.5) * s)), 2, (0, 255, 0), -1)
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:crop.shape[0], :crop.shape[1]] = crop
    real = [f for f in findings if f['kind'] != 'consistent with a shadow']
    lines = [(title, (255, 255, 255))]
    if whole is not None and whole > 0:
        lines.append((f'DETECTOR: FAIL - this outline is consistent with a shadow on the floor (log BF {whole:.0f})', (80, 80, 255)))
    elif not real:
        lines.append(('DETECTOR: PASS - explained', (80, 255, 80)))
    else:
        lines.append((f'DETECTOR: FAIL - {len(real)} problem(s)', (80, 80, 255)))
    for f in sorted(real, key=lambda f: -f['gain'])[:4]:
        where = {'outside': 'just outside', 'inside': 'just inside', 'on': 'along'}[f['side']]
        lines.append((f' - {f["kind"]} ({where} {f["segs"]} segment(s), {f["n"]} px, net {f["gain"]:.0f} nats)', (210, 210, 210)))
    sh = [f for f in findings if f['kind'] == 'consistent with a shadow']
    if sh:
        lines.append((f' - next to it, consistent with a shadow: {sum(f["n"] for f in sh)} px (not counted)', (170, 170, 170)))
    cover = (mask & truth).sum() / max(1, truth.sum())
    extra = (mask & ~truth).sum() / max(1, mask.sum())
    lines.append((f'truth, for scoring only: cover {cover:.2f}  extra {extra:.2f}', (150, 150, 150)))
    head = np.zeros((10 + 15 * len(lines), size, 3), np.uint8)
    for i, (t, col) in enumerate(lines):
        cv2.putText(head, t, (4, 13 + 15 * i), 0, 0.33, col, 1)
    return np.vstack([head, canvas])


def masks_of(d, k, which):
    tg = int(d['target_geom'])
    if which == 'true':
        return [(d['seg_id'][j] == tg) & (d['seg_type'][j] == 5) for j in (k - 1, k)]
    return [d['tracker_mask'][k - 1], d['tracker_mask'][k]]


def main():
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == '--truth-all':
        for world in sys.argv[2:]:
            d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
            inp = Inputs(d, world)
            fails = []
            n = 0
            for k in range(2, d['noisy'].shape[0]):
                m = masks_of(d, k, 'true')
                if m[0].sum() < 50 or m[1].sum() < 50:
                    continue
                mem, n_mem = V2.floor_memory(inp, k)
                ms, findings, whole = check(inp, k, m[0], m[1], mem, n_mem)
                real = [f for f in findings if f['kind'] != 'consistent with a shadow']
                n += 1
                if real or (whole is not None and whole > 0):
                    fails.append((k, [(f['kind'], f['n'], round(f['gain'])) for f in real], whole))
                print(f'{world} {k}: {"FAIL" if fails and fails[-1][0] == k else "pass"}', flush=True)
            print(f'== {world}: true outline false alarms {len(fails)}/{n}', flush=True)
            for f in fails:
                print('   ', f, flush=True)
        return
    want = {}
    for a in sys.argv[1:]:
        w, k = a.split(':')
        want.setdefault(w, []).append(int(k))
    for world, ks in want.items():
        d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')  # truth: drawing and scores only
        inp = Inputs(d, world)
        for k in ks:
            truth = masks_of(d, k, 'true')
            mem, n_mem = V2.floor_memory(inp, k)
            rows = []
            for name in ('tracker', 'true'):
                m = masks_of(d, k, name)
                if m[0].sum() < 10 or m[1].sum() < 10:
                    print(world, k, name, 'no outline in one of the two frames')
                    continue
                ms, findings, whole = check(inp, k, m[0], m[1], mem, n_mem)
                summ = '; '.join(f'{f["kind"]} {f["side"]} {f["segs"]}seg {f["n"]} net{f["gain"]:.0f}' for f in findings) or 'none'
                print(f'{world} {k} {name:7s}: whole-shadow BF {whole if whole is None else round(whole)} | A_ph {ms["A_ph"]:.1f} A_fl {ms["A_fl"]:.1f} rim {ms["rim"]} | {summ}', flush=True)
                rows.append(panel(inp, k, m[1], findings, whole, truth[1], f'{world} frame {k}: {"current tracker" if name == "tracker" else "true"} outline'))
            if rows:
                h = max(r.shape[0] for r in rows)
                img = np.hstack([np.pad(r, ((0, h - r.shape[0]), (0, 6), (0, 0))) for r in rows])
                leg = np.zeros((10 + 15 * len(LEGEND), img.shape[1], 3), np.uint8)
                for i, t in enumerate(LEGEND):
                    cv2.putText(leg, t, (4, 13 + 15 * i), 0, 0.33, (200, 200, 200), 1)
                cv2.imwrite(str(OUT / f'{world}_f{k}.png'), np.vstack([img, leg]))


if __name__ == '__main__':
    main()
