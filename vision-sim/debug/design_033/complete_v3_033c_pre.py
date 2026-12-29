"""Design 033: SAM 2's mask completed by pieces judged against three hypotheses, not two.

Why (diagnosis of 032's remaining eye-level errors, debug/design_032/diag_*.txt):
  - floor pieces next to the object were joined because they move with it: they are its SHADOW, and a
    shadow does move with the object. 'moves with M' vs 'background' is the wrong question for them;
  - parts of the object (a short dark face at the floor) were dropped whole because their answer was
    'mostly floor plane', a rule with no evidence behind it;
  - pieces of an answer that did not touch the mask, and pieces < 10 px, were never judged: pinholes;
  - a piece was a label of colour x depth regions, not a connected piece: a detached spur rode along.
  (Measured, blur_width.py: RAFT flow and the depth network carry an object's value only ~1 px past its
  outline, so the errors were not boundary blur.)

Pieces: the part of SAM 2's point answers outside its mask (032: points every 10 px along the outline,
4 px out, 3 levels), cut by the colour regions, the depth regions and the answers' own borders, each
CONNECTED piece (4-connected) on its own, any size.
Judging, growing out from SAM 2's mask: a piece touching the current mask is judged; joined pieces extend
the mask, so pieces behind them are judged next; until nothing more joins. Hypotheses per piece:
  O  part of the object     depth continuous with the mask next to it (Gaussian, the mask's roughness);
                            moves with the mask (its fitted motion); chromaticity of the mask
  S  on the floor           depth on the floor plane (the linear inverse-depth fit over floor rays, its
     (floor, shadow,        own spread); moves either with the object (shadow, reflection) or with the
      reflection)           background, 1/2 each; chromaticity of the floor next to the object
  B  something else         depth uniform over the frame's range; moves with the background; any
                            chromaticity (uniform over the chromaticity triangle, density 2)
  priors O 1/2, S 1/4, B 1/4 (object or not 1/2; not-object split evenly). Joined if O is the most
  probable explanation against S and B together.
Only robot inputs; truth only scores.

  python debug/design_033/complete_v3.py world [--frames=..] [--diag] [--save]
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ('debug/design_032', 'debug/design_029', 'debug/design_027a4'):
    sys.path.insert(0, str(ROOT / p))
import complete_three_cues as C  # noqa: E402
import depth_complete_check as DCC  # noqa: E402
import object_check_v1 as V1  # noqa: E402
import object_check_v4 as V4  # noqa: E402
import object_check_v5 as V5  # noqa: E402
import scene_merge_toy as M_  # noqa: E402
from sensors import Inputs  # noqa: E402

OUT = ROOT / 'debug/design_033'
CACHE = OUT / 'samcache'
TOL = 3  # px of the true outline the user allows either way (scoring only)
ONLY = {int(x) for a in sys.argv if a.startswith('--frames=') for x in a.split('=')[1].split(',')}
DIAG = '--diag' in sys.argv
SHRINK = '--shrink' in sys.argv  # judge SAM 2's own outline pieces too (off: removed more true pixels than false, 033)
LOCAL = '--global-colour' not in sys.argv  # colour references next to the piece (default)
CALIB = '--calib' in sys.argv    # print every judged piece with its truth share (calibration of the prior)
_pr = next((a.split('=')[1] for a in sys.argv if a.startswith('--prior=')), 'size')
PRIOR_O = None if _pr == 'size' else float(_pr)
# P(piece is object | its size / SAM 2's mask size), measured on the 10 runs (prior_size.py, prior_size.txt):
# (log ratio at the bin centre, rate). Large pieces are almost never object (0 of 1409 above 3x the mask);
# the log-prior is interpolated in log ratio, flat beyond the ends (033b)
PRIOR_TABLE = [(-7.608, 0.06443), (-5.207, 0.05494), (-4.056, 0.04521), (-2.905, 0.01591), (-1.753, 0.00949),
               (-0.602, 0.00925), (0.549, 0.002), (1.988, 0.00035)]


HOLE_PRIOR = None  # P(object) for an enclosed hole, measured (hole_prior.py); None: the size table


def prior_o(n, n_mask, hole=False):
    if PRIOR_O is not None:
        return PRIOR_O
    if hole and HOLE_PRIOR is not None:
        return HOLE_PRIOR
    xs_, ps_ = zip(*PRIOR_TABLE)
    return float(np.exp(np.interp(math.log(max(n, 1) / max(n_mask, 1)), xs_, np.log(ps_))))
SAVE = '--save' in sys.argv
DBG_DEPTH = '--dbg-depth' in sys.argv
PARTS_COLOUR = '--mean-colour' not in sys.argv  # object colour = mixture over its parts (033c)
UNCOVERED = '--no-uncovered' not in sys.argv     # pieces from pixels no SAM 2 answer covers (033b)
REGROW_HOLES = '--no-regrow-holes' not in sys.argv  # holes of the grown mask judged too (033b)
W_CONTACT = next((float(a.split('=')[1]) for a in sys.argv if a.startswith('--contact=')), 0.2359)  # contact_weight.py on calib_contact.txt
INNER_SLOPE = '--border-slope' not in sys.argv  # depth slope read off the border (033b)
OWN_MOTION = '--no-own-motion' not in sys.argv  # 'something else' may move on its own (033b)
LOG_ANY_CHROMA = math.log(2.0)  # uniform density over the (r, g) chromaticity triangle of area 1/2
EPS_TABLE = None  # (thickness px, depth outlier rate), from depth_eps.py; None: EPS_DEPTH everywhere


def eps_depth(th):
    if EPS_TABLE is None:
        return EPS_DEPTH
    xs_, ps_ = zip(*EPS_TABLE)
    return float(np.interp(th, xs_, ps_))


EPS_DEPTH = 0.12  # share of pixels where the depth network is > 3 spreads off its model (outlier_rates.py, 10 runs)
EPS_FLOW = 0.11   # same for RAFT flow on the static background (outlier_rates.py)
# chromaticity offset between parts of one surface (faces under different light, several colours on one
# object): 2-D Gaussian mixture fitted on the 10 runs (chroma_faces.py): weights, spreads
CHROMA_MIX = ((0.614, 0.0042), (0.386, 0.0405))


def sam_answers(world, k, rgb, Mk):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f'{world}_{k:03d}.npz'
    if f.exists():
        z = np.load(f)
        if np.array_equal(np.unpackbits(z['m'])[:Mk.size].reshape(Mk.shape).astype(bool), Mk):
            n = int(z['n'])
            return [a.astype(bool) for a in np.unpackbits(z['a'])[:n * Mk.size].reshape(n, *Mk.shape)] if n else []
    ans = C.sam_candidates(rgb, Mk)
    np.savez_compressed(f, m=np.packbits(Mk), n=len(ans), a=np.packbits(np.array(ans, bool)) if ans else np.zeros(1, np.uint8))
    return ans


def floor_fit(D, rays_floor):
    """Linear inverse-depth plane over the floor rays (robust), its spread, and the floor mask (032)."""
    ys, xs = np.nonzero(rays_floor)
    if len(xs) < 500:
        return None, None, np.zeros(D.shape, bool)
    X = np.stack([np.ones(len(xs)), xs, ys], 1).astype(np.float64)
    c = np.linalg.lstsq(X, D[ys, xs], rcond=None)[0]
    for _ in range(5):
        r = D[ys, xs] - X @ c
        w = 1 / np.maximum(np.abs(r), np.median(np.abs(r)) + 1e-9)
        c = np.linalg.lstsq(X * w[:, None], D[ys, xs] * w, rcond=None)[0]
    V, U = np.mgrid[0:D.shape[0], 0:D.shape[1]]
    pred = c[0] + c[1] * U + c[2] * V
    s = 1.4826 * float(np.median(np.abs((D - pred)[rays_floor]))) + 1e-9
    return pred, s, DCC.floor_mask(D, rays_floor)


def find_objects(lab):
    """Bounding slices of labels 1..max (None where absent), like scipy.ndimage.find_objects."""
    n = int(lab.max())
    out = [None] * n
    ys, xs = np.nonzero(lab)
    if not len(ys):
        return out
    v = lab[ys, xs]
    o = np.argsort(v, kind='stable')
    v, ys, xs = v[o], ys[o], xs[o]
    starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(v)]):
        out[v[a] - 1] = (slice(int(ys[a:b].min()), int(ys[a:b].max()) + 1), slice(int(xs[a:b].min()), int(xs[a:b].max()) + 1))
    return out


def lognorm(x, s):
    return -0.5 * (x / s) ** 2 - math.log(math.sqrt(2 * math.pi) * s)


def lognorm2(d2, s):
    return -0.5 * d2 / s ** 2 - math.log(2 * math.pi * s ** 2)


def complete(world, k, d, inp, D, Mk, rf, U, V):
    rgb = d['noisy'][k]
    K = d['K']
    Rc = inp['cam_mat'][k]
    x, y = (U - K[0, 2]) / K[0, 0], (V - K[1, 2]) / K[1, 1]
    rz = (np.stack([x, -y, -np.ones_like(x)], -1) @ Rc.T)[..., 2]
    fpred, s_fl, floor = floor_fit(D, rz < 0)
    back = rf['back'][k].astype(np.float64)
    fx, fy = U + back[0], V + back[1]
    P, Rf = V5.camera(world, k)
    bsx, bsy = V4.bg_source(inp, k, P, Rf)
    rbx, rby = fx - bsx, fy - bsy
    bgpx = ~cv2.dilate(Mk.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool) & np.isfinite(rbx)
    s_f = math.sqrt(float(np.median(rbx[bgpx] ** 2 + rby[bgpx] ** 2)) / 1.386) + 0.05
    A_f = V4.independent_area(rbx, bgpx)
    pxm, pym = C.mask_motion(fx, fy, U, V, Mk, s_f, A_f)
    e_o = (fx - pxm) ** 2 + (fy - pym) ** 2
    e_b = rbx ** 2 + rby ** 2
    fin = np.isfinite(e_o) & np.isfinite(e_b)
    e_o, e_b = np.where(fin, e_o, 0), np.where(fin, e_b, 0)
    # per-pixel motion log-likelihood: Gaussian with the background's spread, or (EPS_FLOW) the flow is off
    # anywhere within the frame's range of flow errors
    R_f = float(np.quantile(np.sqrt(e_b[fin]), 0.999)) + 3 * s_f
    def l_flow(e):
        return np.logaddexp(math.log(1 - EPS_FLOW) - e / (2 * s_f ** 2) - math.log(2 * math.pi * s_f ** 2), math.log(EPS_FLOW) - math.log(math.pi * R_f ** 2))
    flx, fly = back[0], back[1]
    Lo_map = np.where(fin, l_flow(e_o), 0.0)
    Lb_map = np.where(fin, l_flow(e_b), 0.0)
    din = cv2.distanceTransform(Mk.astype(np.uint8), cv2.DIST_L2, 3)
    inner = Mk & (din >= 3)
    s_d = 1.4826 * float(np.median(np.abs(D[inner] - np.median(D[inner])))) + 1e-6 if inner.sum() > 20 else 1e-3
    rng_d = max(float(np.ptp(D)), 1e-6)
    gmag = np.hypot(cv2.Sobel(D, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(D, cv2.CV_64F, 0, 1, ksize=3)) / 8  # per px
    sigma = float(np.median(np.abs(rgb.astype(np.float32)[1:] - rgb.astype(np.float32)[:-1]))) / 0.6745 / math.sqrt(2)
    rgbf = rgb.astype(np.float64) + 1
    bright = rgbf.sum(2)
    chr_ = rgbf[..., :2] / bright[..., None]
    cM, bM = chroma_of(chr_, bright, Mk)
    radius = math.sqrt(Mk.sum() / math.pi)
    dout = cv2.distanceTransform((~Mk).astype(np.uint8), cv2.DIST_L2, 3)
    floor_near = floor & ~Mk & (dout <= radius)
    cF, bF = chroma_of(chr_, bright, floor_near) if floor_near.sum() > 50 else (None, None)
    # pieces
    prev_w = cv2.remap(np.asarray(d['noisy'][k - 1], np.uint8), bsx.astype(np.float32), bsy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lab_c = M_.regions(rgb, M_.edge_thresholds(rgb, prev_w))
    # the object's parts: its colour regions inside SAM 2's mask, with their chroma, brightness, size and area
    # weight. A piece is 'the same surface as SOME part' (a mixture over parts): CHROMA_MIX was measured as
    # part-to-part offsets, not offsets from the whole mask's mean, a colour no face of a two-shade object has
    # (review 033c; walker's dark bottom face)
    pid, pinv, pcnt = np.unique(lab_c[Mk], return_inverse=True, return_counts=True)
    pch = np.zeros((len(pid), 2))
    np.add.at(pch, pinv, chr_[Mk])
    pbr = np.zeros(len(pid))
    np.add.at(pbr, pinv, bright[Mk])
    pch /= pcnt[:, None]
    pbr /= pcnt
    pw = pcnt / pcnt.sum()
    lab_d = DCC.depth_segments(D)
    answers = sam_answers(world, k, rgb, Mk)
    code_all = lab_c.astype(np.int64) * (lab_d.max() + 1) + lab_d
    # pieces: per SAM 2 answer, its part outside the mask cut by the colour x depth regions, each connected
    # part (4-connected) on its own; pieces of different answers may overlap
    plist = []
    hole_ids = set()  # pieces that are enclosed holes of the (grown) mask
    for a in answers:
        area = a & ~Mk
        if not area.any():
            continue
        _, inv = np.unique(np.where(area, code_all, -1), return_inverse=True)
        inv1 = np.where(area, inv.reshape(area.shape) + 1, 0)
        for cval, sl in enumerate(find_objects(inv1), start=1):
            if sl is None:
                continue
            m = inv1[sl] == cval
            n_, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=4)
            for j in range(1, n_):
                q = cc == j
                ys, xs = np.nonzero(q)
                plist.append((sl[0].start + ys, sl[1].start + xs))
    # pixels no SAM 2 answer covers (thin slivers along a crease or at a corner, 033b): the colour x depth
    # regions alone cut them into pieces, each connected part on its own
    if UNCOVERED:
        cov = Mk.copy()
        for a in answers:
            cov |= a
        area = ~cov
        _, inv = np.unique(np.where(area, code_all, -1), return_inverse=True)
        inv1 = np.where(area, inv.reshape(area.shape) + 1, 0)
        for cval, sl in enumerate(find_objects(inv1), start=1):
            if sl is None:
                continue
            m = inv1[sl] == cval
            n_, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=4)
            for j in range(1, n_):
                ys, xs = np.nonzero(cc == j)
                plist.append((sl[0].start + ys, sl[1].start + xs))
    # holes: parts not in the mask but enclosed by it (no point outside the outline asks about them)
    inv_m = (~Mk).astype(np.uint8)
    nh, lh = cv2.connectedComponents(inv_m, connectivity=4)
    edge_ids = set(np.r_[lh[0], lh[-1], lh[:, 0], lh[:, -1]].tolist())
    for j in range(1, nh):
        if j not in edge_ids:
            ys, xs = np.nonzero(lh == j)
            plist.append((ys, xs))
            hole_ids.add(len(plist))
    pieces = np.zeros(Mk.shape, np.int32)   # for the diagnosis only: the last piece covering each pixel
    for i, (ys, xs) in enumerate(plist, start=1):
        pieces[ys, xs] = i
    pad = 6
    sumc = chr_[Mk].sum(0)
    sumb = float(bright[Mk].sum())
    nM = int(Mk.sum())

    def judge(Pp, Oc, y0, y1, x0, x1, ref_c, ref_b, ref_n, hole=False):
        """Log-likelihoods of O / S / B for piece Pp next to the mask part Oc (crops)."""
        Dc = D[y0:y1, x0:x1]
        n = int(Pp.sum())
        # depth: step across the shared border (pixels within 4 px of each other)
        dO = cv2.distanceTransform((~Oc).astype(np.uint8), cv2.DIST_L2, 3)
        dP = cv2.distanceTransform((~Pp).astype(np.uint8), cv2.DIST_L2, 3)
        bR = Pp & (dO <= 4)
        bM_ = Oc & (dP <= 4)
        both = bool(bR.any() and bM_.any())
        step = float(np.median(Dc[bR]) - np.median(Dc[bM_])) if both else 0.0
        # a continuous surface still changes depth across the gap between the two strips (its slope x the
        # gap: a crease between two faces of one object is continuous but sloped); a jump does not stop there
        gap = (float(dO[bR].mean()) + float(dP[bM_].mean())) if both else 0.0
        # the slope is read inside each surface, off the border: within 2 px of it (measured blur ~1 px plus
        # the 3x3 Sobel) the gradient is the jump itself, which inflated s_c (033b: pulsing f15, a 10-sigma
        # jump read as 0.7 sigma). A piece too thin to have such pixels lends the object's slope.
        slope_px = (Pp & (dO >= 3) & (dO <= 8)) | (Oc & (dP >= 3) & (dP <= 8)) if INNER_SLOPE else (bR | bM_)
        g = float(np.median(gmag[y0:y1, x0:x1][slope_px])) if slope_px.any() else 0.0
        s_c = s_d + g * gap
        # each depth model, or (eps) the network is off: uniform over the frame's depth range. The network sees
        # patches of ~14 px, so on a thin piece its depth is mostly a blend with what lies around it: eps
        # depends on the piece's thickness (2 x its largest inner distance), measured (depth_eps.py, 033c)
        th = 2.0 * float(cv2.distanceTransform(np.pad(Pp, 1).astype(np.uint8), cv2.DIST_L2, 3).max())
        eps = eps_depth(th)

        def robust(l):
            return float(np.logaddexp(math.log(1 - eps) + l, math.log(eps) - math.log(rng_d)))
        LO = robust(lognorm(step, s_c))
        parts = dict(dO=LO, step=step / s_c, th=th)
        if DBG_DEPTH:
            parts.update(st100=100 * step, sd100=100 * s_d, g100=100 * g, gap=gap, mP=float(np.median(Dc[Pp])), mO_=float(np.median(Dc[Oc])))
        zf = float(np.median((Dc - fpred[y0:y1, x0:x1])[Pp])) / s_fl if fpred is not None else float('nan')
        parts.update(zf=zf)
        LSp = robust(lognorm(zf * s_fl, s_fl)) if fpred is not None else -math.log(rng_d)
        # something lying on the floor next to the object meets it at the contact line, where floor and object
        # have the same depth (and the network smears the object's depth a few px onto the floor): its depth is
        # the floor plane's, or continuous with the object; weight W_CONTACT measured (contact_weight.py)
        LS = float(np.logaddexp(math.log(1 - W_CONTACT) + LSp, math.log(W_CONTACT) + LO)) if W_CONTACT > 0 else LSp
        parts.update(dSp=LSp)
        LB = -math.log(rng_d)
        if DBG_DEPTH and fpred is not None:
            rf_ = (Dc - fpred[y0:y1, x0:x1])
            ring_ = floor[y0:y1, x0:x1] & ~Pp & ~Oc
            parts.update(fres=float(np.median(rf_[Pp])) / s_fl, fring=float(np.median(rf_[ring_])) / s_fl if ring_.any() else 99.0, sfl100=100 * s_fl)
        # motion
        mo = float(Lo_map[y0:y1, x0:x1][Pp].sum()) / A_f
        mb = float(Lb_map[y0:y1, x0:x1][Pp].sum()) / A_f
        parts.update(dS=LS, mO=mo, mB=mb)
        # a shadow or reflection on the floor moves with the object or with the background, never on its own
        LS += np.logaddexp(mo, mb) - math.log(2)
        if OWN_MOTION:
            # a part may also move on its own: one translation fitted to the piece, scored by its evidence
            # (Laplace, translation uniform over the disc of radius R_f: the fit's gain is paid back by
            # log(n_eff R_f^2 / 2 s_f^2); at one independent sample this is exactly the uniform density).
            # Both for something else AND for the object: a face of a turning rigid object at another depth
            # moves differently from the mask's affine motion (033b: walker f145, a true face 1 680 px, lost
            # when only 'something else' had this option). Only mask-motion vs background-motion discriminates.
            fvx, fvy = flx[y0:y1, x0:x1][Pp], fly[y0:y1, x0:x1][Pp]
            ok_ = np.isfinite(fvx) & np.isfinite(fvy)
            if ok_.sum() >= 1:
                tx, ty = float(np.median(fvx[ok_])), float(np.median(fvy[ok_]))
                e_w = (fvx[ok_] - tx) ** 2 + (fvy[ok_] - ty) ** 2
                n_eff = max(n / A_f, 1e-9)
                mw = float(l_flow(e_w).sum()) / A_f - max(math.log(n_eff * R_f ** 2 / (2 * s_f ** 2)), 0.0)
                parts.update(mW=mw)
                mo = float(np.logaddexp(mo, mw) - math.log(2))
                mb = float(np.logaddexp(mb, mw) - math.log(2))
        LO += mo
        LB += mb
        # colour
        cP, bP = chroma_of(chr_[y0:y1, x0:x1], bright[y0:y1, x0:x1], Pp)

        def sc(b_ref, n_ref):  # noise of the two means' difference
            return sigma / max(min(b_ref, bP), 1) / math.sqrt(max(min(n, n_ref) / 3.9 ** 2, 1)) * math.sqrt(2)

        def same_surface(d2, s_noise):
            return float(np.logaddexp(*[math.log(w_) + lognorm2(d2, math.hypot(s_, s_noise)) for w_, s_ in CHROMA_MIX]))
        # floor reference: the floor right next to the piece (a shadow has the colour of the floor beside it);
        # the object's reference stays the whole mask (a local one drifts along a chain of joined pieces: tried,
        # leaked 701 px at wood_fast f150)
        if LOCAL:
            ring_f = floor[y0:y1, x0:x1] & ~Oc & ~Pp & (dP <= 4)
            chc, brc = chr_[y0:y1, x0:x1], bright[y0:y1, x0:x1]
            if ring_f.sum() >= 3:
                cF_, bF_ = chroma_of(chc, brc, ring_f)
                nF_ = int(ring_f.sum())
            else:
                cF_, bF_, nF_ = cF, bF, int(floor_near.sum())
        else:
            cF_, bF_, nF_ = cF, bF, int(floor_near.sum())
        if PARTS_COLOUR:
            cO = float(np.logaddexp.reduce([math.log(pw[q]) + same_surface(float(((cP - pch[q]) ** 2).sum()), sc(pbr[q], int(pcnt[q])))
                                            for q in range(len(pid))]))
        else:
            cO = same_surface(float(((cP - ref_c) ** 2).sum()), sc(ref_b, ref_n))
        cS = same_surface(float(((cP - cF_) ** 2).sum()), sc(bF_, nF_)) if cF_ is not None else LOG_ANY_CHROMA
        parts.update(cO=cO, cS=cS)
        LO += cO
        LS += cS
        LB += LOG_ANY_CHROMA
        po = prior_o(n, nM, hole)
        j = LO + math.log(po) > np.logaddexp(LS + math.log((1 - po) / 2), LB + math.log((1 - po) / 2))
        return dict(n=n, O=LO, S=LS, B=LB, joined=bool(j), parts=parts, hole=hole)

    def crop(sl):
        return max(sl[0].start - pad, 0), min(sl[0].stop + pad, 360), max(sl[1].start - pad, 0), min(sl[1].stop + pad, 640)

    # 1. SAM 2's own mask, judged the same way: its pieces (colour x depth regions, connected) on its
    # outline, each against the rest of the mask; the largest piece is the reference and is not judged
    code_in = np.where(Mk, lab_c.astype(np.int64) * (lab_d.max() + 1) + lab_d, -1)
    _, inv_in = np.unique(code_in, return_inverse=True)
    inv_in = np.where(Mk, inv_in.reshape(Mk.shape) + 1, 0)
    mp = np.zeros(Mk.shape, np.int32)
    n_m = 0
    for cval, sl in enumerate(find_objects(inv_in), start=1):
        if sl is None:
            continue
        m = inv_in[sl] == cval
        n_, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=4)
        sub = mp[sl]
        sub[m] = cc[m] + n_m
        n_m += n_ - 1
    out = Mk.copy()
    removed = {}
    if n_m > 1 and SHRINK:
        sizes = np.bincount(mp.ravel(), minlength=n_m + 1)
        core = int(np.argmax(sizes[1:])) + 1
        outline = Mk & ~cv2.erode(Mk.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        mslices = find_objects(mp)
        for i in [int(i) for i in np.unique(mp[outline]) if i > 0 and i != core]:
            y0, y1, x0, x1 = crop(mslices[i - 1])
            Pp = mp[y0:y1, x0:x1] == i
            n = int(Pp.sum())
            ref_n = nM - n
            if ref_n < 30:
                continue
            ref_c = (sumc - chr_[y0:y1, x0:x1][Pp].sum(0)) / ref_n
            ref_b = (sumb - float(bright[y0:y1, x0:x1][Pp].sum())) / ref_n
            r = judge(Pp, Mk[y0:y1, x0:x1] & ~Pp, y0, y1, x0, x1, ref_c, ref_b, ref_n)
            if not r['joined']:
                removed[i] = r
                out[y0:y1, x0:x1] &= ~Pp
    # 2. growing out from it
    judged = {}
    hole_seen = set()  # exact pixel sets already judged as enclosed holes
    while True:
        touch = cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~out
        front = [i for i, (ys, xs) in enumerate(plist, start=1) if i not in judged and touch[ys, xs].any()]
        if not front:
            break
        grew = False
        for i in front:
            ys, xs = plist[i - 1]
            keep = ~out[ys, xs]
            if not keep.any():
                judged[i] = dict(n=0, O=0, S=0, B=0, joined=True, parts={})
                continue
            ys, xs = ys[keep], xs[keep]
            y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + 1 + pad, 360), max(xs.min() - pad, 0), min(xs.max() + 1 + pad, 640)
            Pp = np.zeros((y1 - y0, x1 - x0), bool)
            Pp[ys - y0, xs - x0] = True
            r = judge(Pp, out[y0:y1, x0:x1], y0, y1, x0, x1, cM, bM, nM, hole=i in hole_ids)
            r['ys'], r['xs'] = ys, xs
            judged[i] = r
            if r['joined']:
                out[ys, xs] = True
                grew = True
        if not grew and REGROW_HOLES:
            # parts left enclosed by the grown mask (e.g. a crease between the mask and a joined face) are
            # pieces too; judge them, then growth goes on
            nh, lh = cv2.connectedComponents((~out).astype(np.uint8), connectivity=4)
            edge_ids = set(np.r_[lh[0], lh[-1], lh[:, 0], lh[:, -1]].tolist())
            # keyed on the exact pixel set still unchosen: a region equal to a piece rejected from outside is
            # judged once more, now as a hole (review 033c: the old key, on the original piece, skipped it)
            added = False
            for j in range(1, nh):
                if j in edge_ids:
                    continue
                ys, xs = np.nonzero(lh == j)
                key = (ys * 640 + xs).tobytes()
                if key in hole_seen:
                    continue
                hole_seen.add(key)
                plist.append((ys, xs))
                hole_ids.add(len(plist))
                added = True
            if added:
                continue
        if not grew:
            break
    complete.removed = (mp, removed)
    return out, pieces, judged


def chroma_of(chr_, bright, m):
    return chr_[m].mean(0), float(bright[m].mean())


def holes_of(m):
    """Pixels not chosen but enclosed by the chosen region (4-connected parts of ~m off the frame border)."""
    nh, lh = cv2.connectedComponents((~m).astype(np.uint8), connectivity=4)
    edge = np.unique(np.r_[lh[0], lh[-1], lh[:, 0], lh[:, -1]])
    return (lh > 0) & ~np.isin(lh, edge)


def eye_errors(m, t):
    """Wrong pixels by the user's criterion (scoring only): target missed more than TOL px inside the true
    outline, chosen pixels more than TOL px outside it. A hole within TOL is fine too (user, 2026-11-04,
    revising the earlier 'holes always count')."""
    din = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 3)
    dot = cv2.distanceTransform((~t).astype(np.uint8), cv2.DIST_L2, 3)
    return t & ~m & (din > TOL), m & ~t & (dot > TOL)


def save_zoom(world, k, rgb, t, Mk, out, miss, far, tag):
    ys, xs = np.nonzero(t | out)
    y0, y1, x0, x1 = max(ys.min() - 10, 0), min(ys.max() + 10, 360), max(xs.min() - 10, 0), min(xs.max() + 10, 640)
    img = rgb[y0:y1, x0:x1].copy()
    o = img.copy()
    tt, mm = t[y0:y1, x0:x1], out[y0:y1, x0:x1]
    o[mm & tt] = (0.5 * o[mm & tt] + [0, 110, 0]).astype(np.uint8)
    o[mm & ~tt] = (255, 0, 255)
    o[tt & ~mm] = (255, 255, 0)
    o[miss[y0:y1, x0:x1]] = (255, 0, 0)
    o[far[y0:y1, x0:x1]] = (0, 0, 255)
    s = max(1, int(420 / max(o.shape[:2])))
    big = np.hstack([cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST), np.full((img.shape[0] * s, 6, 3), 255, np.uint8),
                     cv2.resize(o, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)])
    (OUT / f'zoom_{tag}').mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / f'zoom_{tag}' / f'{world}_f{k:03d}.png'), cv2.cvtColor(big, cv2.COLOR_RGB2BGR))


def evaluate(world):
    d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
    inp = Inputs(d, world)
    Dall = np.load(ROOT / f'data/seq029/depth_{world}.npy')
    S = np.load(ROOT / f'debug/design_031/sam2_{world}.npz')['masks']
    rf = np.load(ROOT / f'data/seq029/raft_{world}.npz')
    tg = int(d['target_geom'])
    V, U = np.mgrid[0:360, 0:640].astype(np.float64)
    final = S.copy()
    n = bad_eye = bad_strict = 0
    for k in range(1, Dall.shape[0]):
        if ONLY and k not in ONLY:
            continue
        Mk = S[k]
        if Mk.sum() < 30:
            continue
        out, pieces, judged = complete(world, k, d, inp, Dall[k].astype(np.float64), Mk, rf, U, V)
        final[k] = out
        t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
        if t.sum() <= 50:  # scoring only
            continue
        n += 1
        if CALIB:
            for j in judged.values():
                if j['n']:
                    print(f"CAL {world} {k} {j['n']} {float(t[j['ys'], j['xs']].mean()):.3f} {float((d['seg_id'][k][j['ys'], j['xs']] == 0).mean()):.3f} {j['O']:.3f} {j['S']:.3f} {j['B']:.3f} hole={int(j.get('hole', False))} " + " ".join(f"{a_}={b_:+.2f}" for a_, b_ in j["parts"].items()) + f" y{int(j['ys'].mean())} x{int(j['xs'].mean())}")
        miss, far = eye_errors(out, t)
        strict = (out & t).sum() / t.sum() >= 0.9 and (out & ~t).sum() / max(1, out.sum()) <= 0.1
        bad_strict += not strict
        if miss.any() or far.any():
            bad_eye += 1
            if DIAG:
                parts = []
                left = miss.copy()
                for i, j in judged.items():
                    if not j['n']:
                        continue
                    a = int(left[j['ys'], j['xs']].sum())  # attribution by the pixels this piece judged (review 033c)
                    if a:
                        parts.append(f"{a}px in piece {i}{' (hole)' if j.get('hole') else ''} [{j['n']}px, {100 * float(t[j['ys'], j['xs']].mean()):.0f}% true] O{j['O']:+.1f} S{j['S']:+.1f} B{j['B']:+.1f} {'J' if j['joined'] else 'no'} " + ' '.join(f'{a_}={b_:+.1f}' if isinstance(b_, float) else f'{a_}={b_}' for a_, b_ in j['parts'].items()))
                        left[j['ys'], j['xs']] = False
                if left.any():
                    unj = left & (pieces > 0)
                    parts.append(f'{int(unj.sum())}px in never-reached pieces, {int((left & (pieces == 0)).sum())}px in no answer')
                for i, j in judged.items():
                    if not (j['joined'] and j['n']):
                        continue
                    a = int(far[j['ys'], j['xs']].sum())  # the pixels this piece itself added
                    if a:
                        parts.append(f"FAR {a}px piece {i} [{j['n']}px] O{j['O']:+.1f} S{j['S']:+.1f} B{j['B']:+.1f} " + ' '.join(f'{a_}={b_:+.1f}' if isinstance(b_, float) else f'{a_}={b_}' for a_, b_ in j['parts'].items()))
                if (far & Mk).any():
                    parts.append(f'FAR {int((far & Mk).sum())}px in SAM 2 mask (kept)')
                mp, rem = complete.removed
                for i, j in rem.items():
                    parts.append(f"REMOVED SAM piece [{j['n']}px, {100 * float((t & (mp == i)).sum()) / j['n']:.0f}% true] O{j['O']:+.1f} S{j['S']:+.1f} B{j['B']:+.1f} " + ' '.join(f'{a_}={b_:+.1f}' for a_, b_ in j['parts'].items()))
                din_ = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 3)
                dot_ = cv2.distanceTransform((~t).astype(np.uint8), cv2.DIST_L2, 3)
                dm = float(din_[t & ~out].max()) if (t & ~out).any() else 0.0
                df = float(dot_[out & ~t].max()) if (out & ~t).any() else 0.0
                print(f'   {world} f{k}: miss {int(miss.sum())} far {int(far.sum())} deepest miss {dm:.1f}px far {df:.1f}px: ' + '; '.join(parts), flush=True)
            if SAVE:
                save_zoom(world, k, d['noisy'][k], t, Mk, out, miss, far, 'v3')
    if not ONLY:
        np.savez_compressed(OUT / f'v3_{world}.npz', masks=final)
    print(f'{world:22s} frames {n}: eye-level wrong {bad_eye}, strict-metric wrong {bad_strict}', flush=True)


if __name__ == '__main__':
    for w in [a for a in sys.argv[1:] if not a.startswith('--')]:
        evaluate(w)
