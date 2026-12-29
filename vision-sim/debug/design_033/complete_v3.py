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
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frame_size import HEIGHT as IMG_H, WIDTH as IMG_W  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('debug/design_032', 'debug/design_029', 'debug/design_027a4'):
    sys.path.insert(0, str(ROOT / p))
import complete_three_cues as C  # noqa: E402
import depth_complete_check as DCC  # noqa: E402
import object_check_v1 as V1  # noqa: E402
import object_check_v4 as V4  # noqa: E402
import object_check_v5 as V5  # noqa: E402
import scene_merge_toy as M_  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'design_035'))
import photo as P35  # noqa: E402
from sensors import Inputs  # noqa: E402

OUT = ROOT / 'debug/design_033'
CACHE = OUT / 'samcache'
TOL = 3  # px of the true outline the user allows either way (scoring only)
ONLY = {int(x) for a in sys.argv if a.startswith('--frames=') for x in a.split('=')[1].split(',')}
DIAG = '--diag' in sys.argv
SHRINK = '--no-shrink' not in sys.argv  # judge SAM 2's own outline pieces, with their own measured prior and temporal rates (033d; 033: with the outside prior it removed true faces)
SHRINK_RECORD = '--shrink-record' in sys.argv  # judge SAM 2's outline pieces and record them (CAL sam=1), remove none
LOCAL = '--global-colour' not in sys.argv  # colour references next to the piece (default)
CALIB = '--calib' in sys.argv    # print every judged piece with its truth share (calibration of the prior)
_pr = next((a.split('=')[1] for a in sys.argv if a.startswith('--prior=')), 'size')
PRIOR_O = None if _pr in ('size', 'hist') else float(_pr)
# 033g (causal tree): the prior of a piece comes from the WHOLE object's past, not from the piece's own size (a
# property of how pieces are cut, not of the world). Under 'object' a pixel was where the object's motion puts it
# (followed back by the mask's motion, not by its own flow: on a thin strip between two motions RAFT mixes them,
# 034: wood_fast s302 f68, own flow 0.6..32 px, the box's 1 px); under 'not object' where its own flow puts it.
# hA / hB = mean previous probability of object at those two sources. P(object | sam, thickness bin, hA > 1/2,
# hB > 1/2) measured on full runs of the final system (hist_prior.py); 'none': no previous frame
HIST = _pr == 'hist'
# hist_prior.py on calib_hist1b.txt (old decisions; to be re-measured on the new system's own runs)
HIST_TABLE = {(0, 'none'): 0.05737, (0, 0, 0, 0): 0.0576, (0, 0, 0, 1): 0.06069, (0, 0, 1, 0): 0.20942, (0, 0, 1, 1): 0.32292, (0, 1, 0, 0): 0.00487, (0, 1, 0, 1): 0.01955, (0, 1, 1, 0): 0.30882, (0, 1, 1, 1): 0.93655, (0, 2, 0, 0): 3e-05, (0, 2, 0, 1): 0.00129, (0, 2, 1, 0): 0.25, (0, 2, 1, 1): 0.99375, (1, 'none'): 0.44111, (1, 0, 0, 0): 0.33586, (1, 0, 0, 1): 0.28808, (1, 0, 1, 0): 0.5604, (1, 0, 1, 1): 0.7504, (1, 1, 0, 0): 0.42308, (1, 1, 0, 1): 0.7, (1, 1, 1, 0): 0.94444, (1, 1, 1, 1): 0.99803, (1, 2, 1, 1): 0.999, (1, 2, 0, 0): 0.5, (1, 2, 0, 1): 0.5, (1, 2, 1, 0): 0.5}
HIST_TH = (2.5, 6.5)


# appearance change, a child of 'object or not' AND of the history cell (a new face changes what it covers; a part
# that was object already may or may not): P(share of changed pixels in bin | object or not, sam, hA > 1/2,
# hB > 1/2), measured on full runs (appear_table.py). Bins of the changed share:
APPEAR = '--appear' in sys.argv
APPEAR_BINS = (0.25, 0.5, 0.75)
# appear_table.py on calib_hist1b.txt (same)
APPEAR_TABLE = {(1, 0, 0, 0): [0.01481, 0.00386, 0.01116, 0.97017], (1, 0, 0, 1): [0.09397, 0.01596, 0.03014, 0.85993], (1, 0, 1, 0): [0.01328, 0.00025, 0.0208, 0.96566], (1, 0, 1, 1): [0.02612, 0.00373, 0.01391, 0.95624], (1, 1, 0, 0): [0.03985, 0.00715, 0.02293, 0.93007], (1, 1, 0, 1): [0.02918, 0.00394, 0.03864, 0.92823], (1, 1, 1, 0): [0.00398, 0.0008, 0.00929, 0.98593], (1, 1, 1, 1): [0.01325, 0.00321, 0.01672, 0.96682], (0, 0, 0, 0): [0.83628, 0.02183, 0.03084, 0.11105], (0, 0, 0, 1): [0.50341, 0.11355, 0.08492, 0.29812], (0, 0, 1, 0): [0.5313, 0.03009, 0.07353, 0.36508], (0, 0, 1, 1): [0.43382, 0.07821, 0.07955, 0.40842], (0, 1, 0, 0): [0.27715, 0.01785, 0.12287, 0.58212], (0, 1, 0, 1): [0.32216, 0.01598, 0.0768, 0.58505], (0, 1, 1, 0): [0.23942, 0.01883, 0.09459, 0.64717], (0, 1, 1, 1): [0.18832, 0.02385, 0.11266, 0.67516]}


def appear_ll(sam, a, b, fc):
    bi = sum(fc >= x for x in APPEAR_BINS)
    key = (int(sam), int(a > 0.5), int(b > 0.5))
    return math.log(APPEAR_TABLE[(1,) + key][bi]), math.log(APPEAR_TABLE[(0,) + key][bi])


# 034: units are whole surfaces across SAM 2's outline, SAM 2 a cue counted once, history in three levels
# (< 0.1 sure not, 0.1-0.9 unsure, > 0.9 sure: a near-tie lost one frame is not 'surely not object' the next;
# pulsing f45: 0.21 binned with 0.00)
FACES = '--faces' in sys.argv
# {(thickness bin, level hA, level hB) or 'none': P(object)}; FIRST PASS: hist_prior3.py on calib_hist1b.txt (old units)
HIST3_TABLE = {(0, 0, 0): 0.11846, (0, 0, 1): 0.23131, (0, 0, 2): 0.1127, (0, 1, 0): 0.27171, (0, 1, 1): 0.58627, (0, 1, 2): 0.39465, (0, 2, 0): 0.35495, (0, 2, 1): 0.74791, (0, 2, 2): 0.60297, (1, 0, 0): 7e-05, (1, 0, 1): 0.01326, (1, 0, 2): 0.02327, (1, 1, 0): 0.02406, (1, 1, 1): 0.8064, (1, 1, 2): 0.8354, (1, 2, 0): 0.1, (1, 2, 1): 0.97566, (1, 2, 2): 0.99942, (2, 0, 0): 1e-05, (2, 0, 1): 9e-05, (2, 0, 2): 0.00145, (2, 1, 0): 0.01136, (2, 1, 1): 0.7, (2, 1, 2): 0.95, (2, 2, 1): 0.96154, (2, 2, 2): 0.99925, 'none': 0.18049, (2, 2, 0): 0.5}
# {(obj, thickness bin): [P(share 0), P(0 < share < 1/2), P(1/2 <= share < 1), P(share 1)]}; FIRST PASS: sam_table.py --init
SAM_TABLE = {(1, 0): [0.22865, 0.01, 0.01, 0.75135], (1, 1): [0.16587, 0.01, 0.01, 0.81413], (1, 2): [0.31725, 0.01, 0.01, 0.66275], (0, 0): [0.71093, 0.01, 0.01, 0.26907], (0, 1): [0.97895, 0.01, 0.01, 0.00105], (0, 2): [0.97999, 0.01, 0.01, 1e-05]}


def level(p):
    return 0 if p < 0.1 else 2 if p > 0.9 else 1


def hist_prior3(th, a, b):
    if a is None or not np.isfinite(a) or not np.isfinite(b):
        return HIST3_TABLE['none']
    return HIST3_TABLE[(sum(th >= x for x in HIST_TH), level(a), level(b))]


def hist_prior(sam, th, a, b):
    if a is None or not np.isfinite(a) or not np.isfinite(b):
        return HIST_TABLE[(int(sam), 'none')]
    tb = sum(th >= x for x in HIST_TH)
    return HIST_TABLE[(int(sam), tb, int(a > 0.5), int(b > 0.5))]
# P(piece is object | its size / SAM 2's mask size), measured on the 10 runs (prior_size.py, prior_size.txt):
# (log ratio at the bin centre, rate). Large pieces are almost never object (0 of 1409 above 3x the mask);
# the log-prior is interpolated in log ratio, flat beyond the ends (033b)
PRIOR_TABLE = [(-7.608, 0.06443), (-5.207, 0.05494), (-4.056, 0.04521), (-2.905, 0.01591), (-1.753, 0.00949),
               (-0.602, 0.00925), (0.549, 0.002), (1.988, 0.00035)]


HOLE_PRIOR = None  # P(object) for an enclosed hole, measured (hole_prior.py); None: the size table


# P(object | an outline piece of SAM 2's own mask, its size / mask size), measured on 11 608 pieces of 290
# frames (sam_prior.py on calib_sam.txt, sam_prior.txt, 033d): slivers ~50 %, pieces >= 3 % of the mask 96-99 %
SAM_PRIOR_TABLE = [(-7.091, 0.47166), (-5.372, 0.59835), (-4.192, 0.57639), (-2.976, 0.96392), (-1.63, 0.99462),
                   (-1.039, 0.96667)]


def prior_o(n, n_mask, hole=False, sam=False):
    if PRIOR_O is not None:
        return PRIOR_O
    if sam and SAM_PRIOR_TABLE is not None:
        xs_, ps_ = zip(*SAM_PRIOR_TABLE)
        return float(np.exp(np.interp(math.log(max(n, 1) / max(n_mask, 1)), xs_, np.log(ps_))))
    if hole and HOLE_PRIOR is not None:
        return HOLE_PRIOR
    xs_, ps_ = zip(*PRIOR_TABLE)
    return float(np.exp(np.interp(math.log(max(n, 1) / max(n_mask, 1)), xs_, np.log(ps_))))
SAVE = '--save' in sys.argv
PHOTO = '--photo' in sys.argv  # 035: prediction test instead of the flow-based motion cue
SAVE_LC = '--save-lc' in sys.argv  # per-pixel evidence for the smoother (034): debug/design_033/lc_<world>.npz
DBG_DEPTH = '--dbg-depth' in sys.argv
# (thickness upper bound, P(piece mostly in our previous result | object), same | not object), measured on all
# frames of the full runs with the cue off (temporal_rates.py on full_v3d.txt, temporal_rates.txt, 033c; the first
# estimate from 39 sampled object pieces had 1 % for a missing face, 16 % measured: newly visible faces)
TEMPORAL_TABLE = [(2.5, 0.5095, 0.3779), (6.5, 0.8411, 0.1307), (1e9, 0.998, 0.0217)]
TEMPORAL = '--no-temporal' not in sys.argv
# baseline fix (034, wood_fast s302 f68): follow the piece back by the OBJECT's motion, not by each pixel's own flow
# (RAFT mixes two motions on a thin strip between them); 'mostly object there' = hA > 1/2. Rates measured on the
# baseline's own full runs (temporal_obj_rates.py on calib_hist1b.txt, temporal_obj_rates.txt)
TEMPORAL_OBJ = '--temporal-obj' in sys.argv
TEMPORAL_OBJ_TABLE = [(2.5, 0.5017, 0.1504), (6.5, 0.7424, 0.0037), (1e9, 0.9896, 0.0001)]
TEMPORAL_OBJ_TABLE_SAM = [(2.5, 0.6345, 0.2735), (6.5, 0.9934, 0.2273), (1e9, 0.999, 0.5)]  # thick non-object SAM pieces: none seen
# the same for outline pieces of SAM 2's OWN mask (SAM 2 repeats its own mistakes frame after frame, so 'in our
# previous result' means less there): temporal_rates.py --sam on calib_sam_t.txt; None: not used for them
TEMPORAL_TABLE_SAM = [(2.5, 0.6935, 0.5241), (6.5, 0.9866, 0.75), (1e9, 0.9891, 0.5)]  # temporal_rates_sam.txt (thick non-object SAM pieces: 1 seen)
# a part of the object moves within SIGMA_DEV px of the mask's motion there, except DEV_OUT of pieces (flow
# errors): motion_dev.py on calib_motion.txt (739 object pieces, 033c)
SIGMA_DEV = next((float(a.split('=')[1]) for a in sys.argv if a.startswith('--sigma-dev=')), 1.005)
DEV_OUT = 0.2
REFINE_HOLES = '--no-refine-holes' not in sys.argv  # graph cut in the holes of the completed mask (033c)
PARTS_COLOUR = '--mean-colour' not in sys.argv
DETACHED = '--keep-detached' not in sys.argv  # bits of SAM 2's mask apart from its body are judged (033c)
B_LOCAL = '--b-uniform' not in sys.argv  # 'something else' may continue the non-floor surface beside it (033c)  # object colour = mixture over its parts (033c)
UNCOVERED = '--no-uncovered' not in sys.argv     # pieces from pixels no SAM 2 answer covers (033b)
REGROW_HOLES = '--no-regrow-holes' not in sys.argv  # holes of the grown mask judged too (033b)
W_CONTACT = next((float(a.split('=')[1]) for a in sys.argv if a.startswith('--contact=')), 0.2359)  # contact_weight.py on calib_contact.txt
INNER_SLOPE = '--border-slope' not in sys.argv  # depth slope read off the border (033b)
OWN_MOTION = '--no-own-motion' not in sys.argv  # 'something else' may move on its own (033b)
LOG_ANY_CHROMA = math.log(2.0)  # uniform density over the (r, g) chromaticity triangle of area 1/2
# depth outlier rate vs the piece's thickness, per model (depth_eps.py on calib_eps.txt, depth_eps.txt, 033c):
# O = continuity with the object (object pieces), S = floor plane or contact (floor pieces)
EPS_TABLE_O = [(1.91, 0.4012), (5.73, 0.0988)]
EPS_TABLE_S = [(1.91, 0.3773), (3.82, 0.0361), (5.73, 0.016), (7.64, 0.0426), (10.38, 0.0532), (15.6, 0.0701),
               (28.65, 0.0639), (67.64, 0.0143)]
EPS_BY_THICKNESS = '--eps-flat' not in sys.argv


def eps_depth(th, table):
    if not EPS_BY_THICKNESS:
        return EPS_DEPTH
    xs_, ps_ = zip(*table)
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


def complete(world, k, d, inp, D, Mk, rf, U, V, prev=None):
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
    pctx = P35.context(rgb, np.asarray(d['noisy'][k - 1]), bsx, bsy, bgpx & np.isfinite(bsx), V4.independent_area) if PHOTO else None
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
    # appearance change (033g, the user's cue): what was at this pixel one frame ago, the camera's motion removed
    # (prev_w), and was NOT object then (our previous probability there <= 1/2: where the object was, the floor it
    # uncovers has changed for sure). Background and floor keep their chromaticity (a light or a shadow scales
    # brightness only); a newly visible face of the object covers them, so its chromaticity changes. 'Changed':
    # the chromaticity difference, in units of its noise (x brightness, as the noise of a ratio), above what only
    # 1 % of the background far from the object reaches (chi-square 2 dof, scale from that background's median)
    chg = qual = None
    if prev is not None:
        pwf = prev_w.astype(np.float64) + 1
        e_c = ((chr_ - pwf[..., :2] / pwf.sum(2)[..., None]) ** 2).sum(2) * bright ** 2
        inside = np.isfinite(bsx) & np.isfinite(bsy) & (bsx >= 0) & (bsx <= 639) & (bsy >= 0) & (bsy <= 359)
        bgq = bgpx & inside
        if bgq.sum() > 100:
            s2 = float(np.median(e_c[bgq])) / 1.386
            chg = e_c > 9.21 * s2
            p_bg = cv2.remap(prev.astype(np.float32), np.where(inside, bsx, 0).astype(np.float32), np.where(inside, bsy, 0).astype(np.float32), cv2.INTER_NEAREST)
            qual = inside & (p_bg <= 0.5)
    lab_c = M_.regions(rgb, M_.edge_thresholds(rgb, prev_w))
    # the object's parts: its colour regions inside SAM 2's mask, with their chroma, brightness, size and area
    # weight. A piece is 'the same surface as SOME part' (a mixture over parts): CHROMA_MIX was measured as
    # part-to-part offsets, not offsets from the whole mask's mean, a colour no face of a two-shade object has
    # (review 033c; walker's dark bottom face)
    # measured off the outline (>= 3 px in, as for s_d): outline pixels are mixed and SAM 2's outline may carry a
    # sliver of the neighbour, which became a 'part' (033c: pulsing f84, a teal piece of the background joined)
    Pm = inner if inner.sum() > 20 else Mk
    pid, pinv, pcnt = np.unique(lab_c[Pm], return_inverse=True, return_counts=True)
    pch = np.zeros((len(pid), 2))
    np.add.at(pch, pinv, chr_[Pm])
    pbr = np.zeros(len(pid))
    np.add.at(pbr, pinv, bright[Pm])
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

    def judge(Pp, Oc, y0, y1, x0, x1, ref_c, ref_b, ref_n, hole=False, sam=False, parts_=None, s_in=None):
        """Log-likelihoods of O / S / B for piece Pp next to the mask part Oc (crops)."""
        Dc = D[y0:y1, x0:x1]
        n = int(Pp.sum())
        # depth: step across the shared border (pixels within 4 px of each other); a piece apart from the object
        # (a separate bit of SAM 2's mask) is compared across its gap: strips reach 3 px beyond the nearest
        # distance, the same 4 px for a touching piece (033c: before, no border meant step 0, 'continuous')
        dO = cv2.distanceTransform((~Oc).astype(np.uint8), cv2.DIST_L2, 3)
        dP = cv2.distanceTransform((~Pp).astype(np.uint8), cv2.DIST_L2, 3)
        reach = 3 + max(float(dO[Pp].min()), 1.0) if Oc.any() and Pp.any() else 4.0
        bR = Pp & (dO <= reach)
        bM_ = Oc & (dP <= reach)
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
        eps_o, eps_s = eps_depth(th, EPS_TABLE_O), eps_depth(th, EPS_TABLE_S)

        def robust(l, eps):
            return float(np.logaddexp(math.log(1 - eps) + l, math.log(eps) - math.log(rng_d)))
        LO = robust(lognorm(step, s_c), eps_o)
        parts = dict(dO=LO, step=step / s_c, th=th)
        if DBG_DEPTH:
            parts.update(st100=100 * step, sd100=100 * s_d, g100=100 * g, gap=gap, mP=float(np.median(Dc[Pp])), mO_=float(np.median(Dc[Oc])))
        zf = float(np.median((Dc - fpred[y0:y1, x0:x1])[Pp])) / s_fl if fpred is not None else float('nan')
        parts.update(zf=zf)
        LSp = robust(lognorm(zf * s_fl, s_fl), eps_s) if fpred is not None else -math.log(rng_d)
        # something lying on the floor next to the object meets it at the contact line, where floor and object
        # have the same depth (and the network smears the object's depth a few px onto the floor): its depth is
        # the floor plane's, or continuous with the object; weight W_CONTACT measured (contact_weight.py)
        LS = float(np.logaddexp(math.log(1 - W_CONTACT) + LSp, math.log(W_CONTACT) + LO)) if W_CONTACT > 0 else LSp
        parts.update(dSp=LSp)
        LB = -math.log(rng_d)
        # something else in depth too: continuous with the non-floor surface beside it outside the object, or a
        # new surface anywhere in the depth range; 1/2 each (the same reasoning as its colour, 033c)
        ring_b = ~floor[y0:y1, x0:x1] & ~Oc & ~Pp & (dP <= 4)
        if B_LOCAL and ring_b.sum() >= 3:
            dB_ = cv2.distanceTransform((~ring_b).astype(np.uint8), cv2.DIST_L2, 3)
            bRb = Pp & (dB_ <= 4)
            if bRb.any():
                step_b = float(np.median(Dc[bRb]) - np.median(Dc[ring_b]))
                gap_b = float(dB_[bRb].mean()) + float(dP[ring_b].mean())
                LB = float(np.logaddexp(math.log(0.5) + robust(lognorm(step_b, s_d + g * gap_b), eps_o), math.log(0.5) - math.log(rng_d)))
                parts.update(dB=LB)
        if DBG_DEPTH and fpred is not None:
            rf_ = (Dc - fpred[y0:y1, x0:x1])
            ring_ = floor[y0:y1, x0:x1] & ~Pp & ~Oc
            parts.update(fres=float(np.median(rf_[Pp])) / s_fl, fring=float(np.median(rf_[ring_])) / s_fl if ring_.any() else 99.0, sfl100=100 * s_fl)
        # motion
        # time: was this piece object in OUR previous result? Each pixel followed back by its own flow (no
        # motion model); 'mostly' = more than half of its pixels. Weighed by the measured rates of that for
        # object and non-object pieces (temporal_rates.py, 033c). Causal: only the previous frame's output.
        hA = hB = None
        if prev is not None:
            sx = np.rint(fx[y0:y1, x0:x1][Pp]).astype(np.int64)
            sy = np.rint(fy[y0:y1, x0:x1][Pp]).astype(np.int64)
            ok_t = (sx >= 0) & (sx < IMG_W) & (sy >= 0) & (sy < IMG_H)
            Tm = float((prev[sy[ok_t], sx[ok_t]] > 0.5).mean()) if ok_t.any() else float('nan')
            hB = float(prev[sy[ok_t], sx[ok_t]].mean()) if ok_t.any() else float('nan')
            ox = np.rint(pxm[y0:y1, x0:x1][Pp])
            oy = np.rint(pym[y0:y1, x0:x1][Pp])
            ok_o = np.isfinite(ox) & np.isfinite(oy)
            ox, oy = ox[ok_o].astype(np.int64), oy[ok_o].astype(np.int64)
            ok_o = (ox >= 0) & (ox < IMG_W) & (oy >= 0) & (oy < IMG_H)
            hA = float(prev[oy[ok_o], ox[ok_o]].mean()) if ok_o.any() else float('nan')
            parts.update(T=Tm, hA=hA, hB=hB)
            if chg is not None:
                q_ = qual[y0:y1, x0:x1][Pp]
                if q_.any():
                    fc = float(chg[y0:y1, x0:x1][Pp][q_].mean())
                    parts.update(fc=fc, nq=float(q_.sum()))
                    if APPEAR and np.isfinite(hA) and np.isfinite(hB):
                        lo_, ln_ = appear_ll((s_in >= 0.5) if FACES else sam, hA, hB, fc)
                        parts.update(aO=lo_, aN=ln_)
                        LO += lo_
                        LS += ln_
                        LB += ln_
            tab_t = TEMPORAL_TABLE_SAM if sam else TEMPORAL_TABLE
            if TEMPORAL_OBJ:
                tab_t = TEMPORAL_OBJ_TABLE_SAM if sam else TEMPORAL_OBJ_TABLE
                Tm = hA
            if TEMPORAL and not HIST and np.isfinite(Tm) and tab_t is not None:
                _, pO, pN = next(r_ for r_ in tab_t if th < r_[0])
                pO, pN = (pO, pN) if Tm > 0.5 else (1 - pO, 1 - pN)
                parts.update(tO=math.log(pO), tN=math.log(pN))
                LO += math.log(pO)
                LS += math.log(pN)
                LB += math.log(pN)
        if PHOTO:
            # 035: the prediction test replaces the flow-based motion cue (analysis by synthesis)
            gy_, gx_ = np.nonzero(Pp)
            gy_, gx_ = gy_ + y0, gx_ + x0
            ftx_, fty_ = flx[gy_, gx_], fly[gy_, gx_]
            okf_ = np.isfinite(ftx_) & np.isfinite(fty_)
            own_ = (float(np.median(ftx_[okf_])), float(np.median(fty_[okf_]))) if okf_.any() else (0.0, 0.0)
            mO_, mS_, mB_, pp_ = P35.photo_ll(gy_, gx_, (pxm[gy_, gx_], pym[gy_, gx_]), (bsx[gy_, gx_], bsy[gy_, gx_]), own_, pctx, SIGMA_DEV, DEV_OUT, R_f)
            parts.update(pp_)
            LO += mO_
            LS += mS_
            LB += mB_
        else:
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
                    n_eff = max(n / A_f, 1.0)  # below one independent sample the piece is one sample
                    ml = float(l_flow(e_w).sum()) / A_f
                    occam = math.log(2 * math.pi * s_f ** 2 / n_eff)  # Laplace: width of the fitted translation
                    # something else: its translation anywhere in the disc of radius R_f
                    mw = ml + occam - math.log(math.pi * R_f ** 2)
                    # the object: a face of the same rigid body moves near the mask's motion there; its deviation
                    # (parallax, rotation over the object's size) has spread SIGMA_DEV, measured on object pieces
                    # (motion_dev.py, 033c). Uniform like 'something else' let a big piece with its own motion tie
                    # (f22: the box behind, 8 436 px, mO = -150 but mW = -3.5 for both)
                    mx = float(np.mean(pxm[y0:y1, x0:x1][Pp] - U[y0:y1, x0:x1][Pp]))
                    my = float(np.mean(pym[y0:y1, x0:x1][Pp] - V[y0:y1, x0:x1][Pp]))
                    dev2 = (tx - mx) ** 2 + (ty - my) ** 2
                    parts.update(mW=mw, dev=math.sqrt(dev2), neff=n_eff, sf=s_f)
                    if SIGMA_DEV is not None:
                        mwo = ml + occam + float(np.logaddexp(math.log(1 - DEV_OUT) + lognorm2(dev2, math.sqrt(SIGMA_DEV ** 2 + s_f ** 2 / n_eff)),
                                                              math.log(DEV_OUT) - math.log(math.pi * R_f ** 2)))
                    else:
                        mwo = mw
                    parts.update(mWo=mwo)
                    mo = float(np.logaddexp(mo, mwo) - math.log(2))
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
            qch, qbr, qcnt, qw = parts_ if parts_ is not None else (pch, pbr, pcnt, pw)
            cO = float(np.logaddexp.reduce([math.log(qw[q]) + same_surface(float(((cP - qch[q]) ** 2).sum()), sc(qbr[q], int(qcnt[q])))
                                            for q in range(len(qw))]))
        else:
            cO = same_surface(float(((cP - ref_c) ** 2).sum()), sc(ref_b, ref_n))
        cS = same_surface(float(((cP - cF_) ** 2).sum()), sc(bF_, nF_)) if cF_ is not None else LOG_ANY_CHROMA
        parts.update(cO=cO, cS=cS)
        LO += cO
        LS += cS
        # something else: either the surface right next to the piece outside the object and off the floor
        # (the piece continues it: f144, the face of the box behind showing below the target), or a new surface
        # of any colour; 1/2 each (033c, review: B had no reference at all)
        cB = LOG_ANY_CHROMA
        if B_LOCAL:
            if ring_b.sum() >= 3:
                cR, bR_ = chroma_of(chr_[y0:y1, x0:x1], bright[y0:y1, x0:x1], ring_b)
                cB = float(np.logaddexp(math.log(0.5) + same_surface(float(((cP - cR) ** 2).sum()), sc(bR_, int(ring_b.sum()))),
                                        math.log(0.5) + LOG_ANY_CHROMA))
        parts.update(cB=cB)
        LB += cB
        if FACES:
            # SAM 2 counted once (034): the share of the surface inside its mask, P(share bin | object or not,
            # thickness bin) measured (sam_table.py); the prior from history alone
            po = hist_prior3(th, hA, hB)
            if s_in is not None and SAM_TABLE is not None:
                tb_ = sum(th >= x for x in HIST_TH)
                sb_ = 0 if s_in <= 0 else 3 if s_in >= 1 else 1 if s_in < 0.5 else 2
                lo_, ln_ = math.log(SAM_TABLE[(1, tb_)][sb_]), math.log(SAM_TABLE[(0, tb_)][sb_])
                parts.update(sO=lo_, sN=ln_)
                LO += lo_
                LS += ln_
                LB += ln_
            parts.update(sin=s_in if s_in is not None else float('nan'))
        else:
            po = hist_prior(sam, th, hA, hB) if HIST else prior_o(n, nM, hole, sam)
        ao = LO + math.log(po)
        an = float(np.logaddexp(LS + math.log((1 - po) / 2), LB + math.log((1 - po) / 2)))
        p_obj = 1.0 / (1.0 + math.exp(min(an - ao, 700.0)))
        parts.update(po=po)
        return dict(n=n, O=LO, S=LS, B=LB, joined=bool(ao > an), parts=parts, hole=hole, sam=sam, pO=p_obj)

    def crop(sl):
        return max(sl[0].start - pad, 0), min(sl[0].stop + pad, IMG_H), max(sl[1].start - pad, 0), min(sl[1].stop + pad, IMG_W)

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
    # SAM 2's mask apart from its main body (8-connected): those bits are pieces, judged like any other (11 of 14
    # such bits on the 10 runs were target, 3 were not: carpet f86, wood_fast f56, pulsing f54)
    detached = set()
    if DETACHED:
        nc, lc, stc, _ = cv2.connectedComponentsWithStats(Mk.astype(np.uint8), connectivity=8)
        if nc > 2:
            main = 1 + int(np.argmax(stc[1:, cv2.CC_STAT_AREA]))
            for j in range(1, nc):
                if j != main:
                    ys_, xs_ = np.nonzero(lc == j)
                    out[ys_, xs_] = False
                    plist.append((ys_, xs_))
                    detached.add(len(plist))
    removed = {}
    sam_judged = []
    if n_m > 1 and (SHRINK or SHRINK_RECORD):
        sizes = np.bincount(mp.ravel(), minlength=n_m + 1)
        core = int(np.argmax(sizes[1:])) + 1
        outline = Mk & ~cv2.erode(Mk.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        mslices = find_objects(mp)
        for i in [int(i) for i in np.unique(mp[outline]) if i > 0 and i != core]:
            y0, y1, x0, x1 = crop(mslices[i - 1])
            Pp = mp[y0:y1, x0:x1] == i
            n_in = int(Pp.sum())
            if FACES:
                # the whole surface (034): SAM 2's outline cuts a face in two (pulsing f45: the box's dark bottom
                # face, 2 rows inside, 2-3 outside, each too thin for depth). The piece plus the pixels OUTSIDE the
                # mask of the same colour x depth region, connected to it through outside pixels, judged as one
                Pi = np.zeros(Mk.shape, bool)
                Pi[y0:y1, x0:x1] = Pp
                yy_, xx_ = np.nonzero(Pi)
                same = (code_all == code_all[yy_[0], xx_[0]]) & (~Mk | Pi)
                _, lab_f = cv2.connectedComponents(same.astype(np.uint8), connectivity=4)
                face = lab_f == lab_f[yy_[0], xx_[0]]
                yy_, xx_ = np.nonzero(face)
                y0, y1, x0, x1 = max(yy_.min() - pad, 0), min(yy_.max() + 1 + pad, IMG_H), max(xx_.min() - pad, 0), min(xx_.max() + 1 + pad, IMG_W)
                Pin = Pi[y0:y1, x0:x1]
                Pp = face[y0:y1, x0:x1]
            else:
                Pin = Pp
            n = n_in
            ref_n = nM - n
            if ref_n < 30:
                continue
            ref_c = (sumc - chr_[y0:y1, x0:x1][Pp].sum(0)) / ref_n
            ref_b = (sumb - float(bright[y0:y1, x0:x1][Pp].sum())) / ref_n
            # the object's parts without this piece (else it matches itself)
            Pg = np.zeros(Mk.shape, bool)
            Pg[y0:y1, x0:x1] = Pin
            Pm_ = Pm & ~Pg
            if Pm_.sum() < 1:
                continue
            u_, inv_, cnt_ = np.unique(lab_c[Pm_], return_inverse=True, return_counts=True)
            ch_ = np.zeros((len(u_), 2))
            np.add.at(ch_, inv_, chr_[Pm_])
            br_ = np.zeros(len(u_))
            np.add.at(br_, inv_, bright[Pm_])
            r = judge(Pp, Mk[y0:y1, x0:x1] & ~Pin, y0, y1, x0, x1, ref_c, ref_b, ref_n, sam=True,
                      parts_=(ch_ / cnt_[:, None], br_ / cnt_, cnt_, cnt_ / cnt_.sum()), s_in=n_in / float(Pp.sum()))
            ys_, xs_ = np.nonzero(Pp)
            r['ys'], r['xs'] = ys_ + y0, xs_ + x0
            sam_judged.append(r)
            if not r['joined'] and not SHRINK_RECORD:
                removed[i] = r
                out[y0:y1, x0:x1] &= ~Pin
            elif r['joined'] and FACES and not SHRINK_RECORD:
                out[y0:y1, x0:x1] |= Pp  # the face's outside part joins with it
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
            y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + 1 + pad, IMG_H), max(xs.min() - pad, 0), min(xs.max() + 1 + pad, IMG_W)
            Pp = np.zeros((y1 - y0, x1 - x0), bool)
            Pp[ys - y0, xs - x0] = True
            r = judge(Pp, out[y0:y1, x0:x1], y0, y1, x0, x1, cM, bM, nM, hole=i in hole_ids, s_in=float(Mk[ys, xs].mean()))
            r['ys'], r['xs'] = ys, xs
            judged[i] = r
            if r['joined']:
                out[ys, xs] = True
                grew = True
        if not grew and detached - set(judged):
            # bits of SAM 2's mask that never came to touch: judged across their gap, against the object's
            # pixels within that reach
            for i in sorted(detached - set(judged)):
                ys, xs = plist[i - 1]
                keep = ~out[ys, xs]
                ys, xs = ys[keep], xs[keep]
                if not len(ys):
                    judged[i] = dict(n=0, O=0, S=0, B=0, joined=True, parts={})
                    continue
                Pg = np.zeros(out.shape, bool)
                Pg[ys, xs] = True
                dg = cv2.distanceTransform((~Pg).astype(np.uint8), cv2.DIST_L2, 3)
                near = out & (dg <= float(dg[out].min()) + 4)
                yy, xx = np.nonzero(near | Pg)
                y0, y1, x0, x1 = max(yy.min() - pad, 0), min(yy.max() + 1 + pad, IMG_H), max(xx.min() - pad, 0), min(xx.max() + 1 + pad, IMG_W)
                r = judge(Pg[y0:y1, x0:x1], out[y0:y1, x0:x1], y0, y1, x0, x1, cM, bM, nM, s_in=float(Mk[ys, xs].mean()))
                r['ys'], r['xs'] = ys, xs
                judged[i] = r
                if r['joined']:
                    out[ys, xs] = True
                    grew = True
            if grew:
                continue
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
                key = (ys * IMG_W + xs).tobytes()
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
    complete.sam_judged = sam_judged
    # probability of object per pixel, passed to the next frame (033g): 1 / 0 where nothing was judged (SAM 2's core,
    # far background), the piece's posterior where it was; later judgements of a pixel overwrite earlier ones
    pmap = out.astype(np.float64)
    for r in list(sam_judged) + [j for j in judged.values() if j['n']]:
        pmap[r['ys'], r['xs']] = r['pO']
    # per-pixel evidence for the two-sided smoother (034, smooth.py): the judged piece's log-likelihood ratio
    # object : not object (not = S or B, 1/2 each) and its prior log-odds; cat 0 never judged outside SAM 2's mask,
    # 1 SAM 2's mask never judged (its core), 2 judged. Later judgements of a pixel overwrite earlier ones
    if SAVE_LC:
        lr_ = np.zeros(Mk.shape, np.float32)
        pr_ = np.zeros(Mk.shape, np.float32)
        cat_ = Mk.astype(np.uint8)
        for r in list(sam_judged) + [j for j in judged.values() if j['n']]:
            lr_[r['ys'], r['xs']] = r['O'] - (float(np.logaddexp(r['S'], r['B'])) - math.log(2))
            po_ = min(max(r['parts']['po'], 1e-12), 1 - 1e-12)
            pr_[r['ys'], r['xs']] = math.log(po_ / (1 - po_))
            cat_[r['ys'], r['xs']] = 2
        complete.lc = (lr_, pr_, cat_)
    if REFINE_HOLES:
        out = refine_holes(rgb, out)
    pmap = np.where(out, np.maximum(pmap, 0.5 + 1e-6), np.minimum(pmap, 0.5))
    complete.pmap = pmap
    return out, pieces, judged


def refine_holes(rgb, m):
    """Final step (033c): the parts left enclosed by the completed mask are decided pixel by pixel by a graph
    cut (OpenCV GrabCut: colour GMMs of the object and its surroundings, edge-aware smoothness). Only the
    holes are open; everything else stays as judged. A real opening keeps the colour of what lies behind and
    stays open (refine_gap_test.py: 0 of 192 synthetic 10x10 and 4x4 openings filled, 2 of 192 2x2 on
    same-coloured wood); pixels of the object left between joined pieces are filled."""
    hol = holes_of(m)
    if not hol.any() or m.sum() < 30:
        return m
    ys, xs = np.nonzero(m)
    h, w = int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1
    # colour models from the object and a surround of half its size each way
    y0, y1 = max(ys.min() - h // 2, 0), min(ys.max() + h // 2 + 1, IMG_H)
    x0, x1 = max(xs.min() - w // 2, 0), min(xs.max() + w // 2 + 1, IMG_W)
    g = np.full(m.shape, cv2.GC_BGD, np.uint8)
    g[m] = cv2.GC_FGD
    g[hol] = cv2.GC_PR_BGD
    gc = np.ascontiguousarray(g[y0:y1, x0:x1])
    img = np.ascontiguousarray(cv2.cvtColor(np.asarray(rgb, np.uint8)[y0:y1, x0:x1], cv2.COLOR_RGB2BGR))
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)
    cv2.grabCut(img, gc, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
    out = m.copy()
    out[y0:y1, x0:x1] |= (gc == cv2.GC_PR_FGD) & hol[y0:y1, x0:x1]
    return out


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
    y0, y1, x0, x1 = max(ys.min() - 10, 0), min(ys.max() + 10, IMG_H), max(xs.min() - 10, 0), min(xs.max() + 10, IMG_W)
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
    _s = np.load(ROOT / f'debug/design_031/sam2_{world}.npz')
    S = _s['masks']
    # frames before the target is first found are not scored (error criterion): the first SAM 2 prompt
    # (036 normal test: the robot tracker's first mask; upper-bound runs: the first visible frame)
    FIRST = int(_s['first']) if 'first' in _s.files else 0
    rf = np.load(ROOT / f'data/seq029/raft_{world}.npz')
    tg = int(d['target_geom'])
    V, U = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float64)
    final = S.copy()
    pmaps = {}  # previous frames' probability of object (033g)
    nf_ = Dall.shape[0]
    LC = (np.zeros((nf_, IMG_H, IMG_W), np.float16), np.zeros((nf_, IMG_H, IMG_W), np.float16), np.zeros((nf_, IMG_H, IMG_W), np.uint8)) if SAVE_LC else None
    done = set()  # frames completed in this run (the temporal cue uses only these)
    n = bad_eye = bad_strict = 0
    for k in range(1, Dall.shape[0]):
        if ONLY and k not in ONLY:
            continue
        if k < FIRST:
            continue
        Mk = S[k]
        if Mk.sum() < 30:
            # nothing to complete; still scored below if the target is visible (review 033e: a lost target
            # must count as wrong, not be skipped)
            t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
            final[k] = Mk
            if t.sum() > 50:
                n += 1
                miss, far = eye_errors(Mk, t)
                bad_strict += 1
                if miss.any() or far.any():
                    bad_eye += 1
                    print(f'   {world} f{k}: LOST (SAM 2 mask {int(Mk.sum())} px, target {int(t.sum())} px)', flush=True)
                    import render_problems as RP
                    print(f'   drawn: {RP.render_frame(world, k, d["noisy"][k], t, Mk, "lost")}', flush=True)
            continue
        out, pieces, judged = complete(world, k, d, inp, Dall[k].astype(np.float64), Mk, rf, U, V,
                                       prev=pmaps.get(k - 1) if (k - 1) in done else None)
        final[k] = out
        pmaps = {k: complete.pmap}
        if SAVE_LC:
            for i_, a_ in enumerate(complete.lc):
                LC[i_][k] = a_
        done.add(k)
        t = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
        if t.sum() <= 50:  # scoring only
            continue
        n += 1
        if CALIB:
            for j in list(judged.values()) + list(getattr(complete, 'sam_judged', [])):
                if j['n']:
                    print(f"CAL {world} {k} {j['n']} {float(t[j['ys'], j['xs']].mean()):.3f} {float((d['seg_id'][k][j['ys'], j['xs']] == 0).mean()):.3f} {j['O']:.3f} {j['S']:.3f} {j['B']:.3f} hole={int(j.get('hole', False))} sam={int(j.get('sam', False))} " + " ".join(f"{a_}={b_:+.2f}" for a_, b_ in j["parts"].items()) + f" y{int(j['ys'].mean())} x{int(j['xs'].mean())}")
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
                    for j in getattr(complete, 'sam_judged', []):
                        a = int(far[j['ys'], j['xs']].sum())
                        if a and j['joined']:
                            parts.append(f"  kept SAM piece with {a} far px [{j['n']}px, {100 * float(t[j['ys'], j['xs']].mean()):.0f}% true] O{j['O']:+.1f} S{j['S']:+.1f} B{j['B']:+.1f} " + ' '.join(f'{a_}={b_:+.1f}' for a_, b_ in j['parts'].items()))
                mp, rem = complete.removed
                for i, j in rem.items():
                    parts.append(f"REMOVED SAM piece [{j['n']}px, {100 * float((t & (mp == i)).sum()) / j['n']:.0f}% true] O{j['O']:+.1f} S{j['S']:+.1f} B{j['B']:+.1f} " + ' '.join(f'{a_}={b_:+.1f}' for a_, b_ in j['parts'].items()))
                din_ = cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 3)
                dot_ = cv2.distanceTransform((~t).astype(np.uint8), cv2.DIST_L2, 3)
                dm = float(din_[t & ~out].max()) if (t & ~out).any() else 0.0
                df = float(dot_[out & ~t].max()) if (out & ~t).any() else 0.0
                print(f'   {world} f{k}: miss {int(miss.sum())} far {int(far.sum())} deepest miss {dm:.1f}px far {df:.1f}px: ' + '; '.join(parts), flush=True)
            # every wrong frame is drawn, always (user, 2026-11-05): original | result, in samples/design_033/problem_frames
            import render_problems as RP
            print(f'   drawn: {RP.render_frame(world, k, d["noisy"][k], t, out, f"miss {int(miss.sum())} far {int(far.sum())}")}', flush=True)
            if SAVE:
                save_zoom(world, k, d['noisy'][k], t, Mk, out, miss, far, 'v3')
    if not ONLY:
        np.savez_compressed(OUT / f'v3_{world}.npz', masks=final)
    if SAVE_LC and not ONLY:
        np.savez_compressed(OUT / f'lc_{world}.npz', lr=LC[0].astype(np.float16), pr=LC[1].astype(np.float16), cat=LC[2], done=np.array(sorted(done)))
    print(f'{world:22s} frames {n}: eye-level wrong {bad_eye}, strict-metric wrong {bad_strict}', flush=True)


if __name__ == '__main__':
    for w in [a for a in sys.argv[1:] if not a.startswith('--')]:
        evaluate(w)
