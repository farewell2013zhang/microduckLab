"""Detector v5 (plan in logs/iteration_028_main_tracker_analysis.md, "v5 work plan"; method review
logs/iteration_029_v5_method_review.md). Step B: which way does each side of each stretch of the
outline move?

For one outline hypothesis (masks at t-1 and t) and the two frames:
  camera     cached fit on the two images with no exclusion mask (cache_camera.py)
  patches    the outline in stretches of SEG px; for each stretch a patch just inside and one just
             outside, beyond the camera blur (measured on the frame's strongest edges)
  surface    for each patch, the log likelihood of every integer displacement d in a window that
             covers the background's displacement and the object's (frame t pixel x came from x+d in
             t-1), each patch with its own brightness gain (light changing) - integer shifts, so no
             interpolation noise; neighbouring pixels counted per measured independent-sample area
  outside    moves with the inside patch next to it (its posterior, widened by +-1 px) / with the
             background (its displacement +-1 px) / on its own (uniform over the window)
  inside     moves with the object (mixture of all inside patches' posteriors) / with the background /
             on its own
Findings: runs of stretches whose net evidence pays ln(L^2) (which stretch was chosen):
  'left out: moves with it', 'taken in: stays with background', 'another motion here'.
When the object's and the background's displacements cannot be told apart in this pair, every
comparison is a tie and nothing is claimed: the outline is reported 'undetermined in this pair'.

Only sensors.Inputs reaches the check. Truth: drawing and scores only.

  python debug/design_029/object_check_v5.py world:frame [...]    -> debug/design_029/v5/*.png
  python debug/design_029/object_check_v5.py --all true|tracker world [...]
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
import edge_ownership as E  # noqa: E402
import object_check_v1 as V1  # noqa: E402
import object_check_v4 as V4  # noqa: E402
from sensors import Inputs  # noqa: E402

OUT = Path(__file__).parent / 'v5'
SEG = 8  # px: the report's resolution along the outline (and the patch depth); decisions are Bayes factors
H_, W_ = IMG_H, IMG_W
_CAM = {}


def camera(world, k):
    if world not in _CAM:
        _CAM[world] = np.load(ROOT / f'data/seq029/cam_{world}.npz')
    c = _CAM[world]
    return c['P'][k], c['R'][k]


def logmeanexp(a):
    a = a[np.isfinite(a)]
    if a.size == 0:
        return -np.inf
    m = a.max()
    return float(m + math.log(np.exp(a - m).mean()))


class Frame:
    """Everything about the frame pair that does not depend on the outline."""

    def __init__(self, d, world, k):
        self.k = k
        self.cur = d['noisy'][k].astype(np.float32)
        self.prev = d['noisy'][k - 1].astype(np.float32)
        P, R = camera(world, k)
        self.bsx, self.bsy = V4.bg_source(d, k, P, R)
        bgpred = cv2.remap(self.prev, self.bsx.astype(np.float32), self.bsy.astype(np.float32), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        seen = bgpred[..., 0] >= 0
        rb = self.cur - bgpred
        self.sigma = float(np.median(np.abs(rb[seen]))) / 0.6745 / math.sqrt(2)
        # independent-sample area of the model error, from the background residual (robust: the
        # pixels the background explains to within 3 noise sd - moving things excluded without a mask)
        still = seen & (np.abs(rb).max(2) < 3 * math.sqrt(2) * self.sigma)
        self.A = V4.independent_area(rb.mean(2), still)
        g = self.cur.mean(2).astype(np.float32)
        self.blur = E.camera_blur(g, self.sigma)
        self.r0 = int(math.ceil(3 * self.blur + 0.5))  # blur (3 sd) + the 2x render averaged down
        self.flow = V4.flows(d['noisy'][k - 1], d['noisy'][k])


def patches(mask, r0):
    lab, loops, pts_of, dout, din = V4.outline_segments(mask, SEG)
    out_band = (~mask) & (dout > r0) & (dout <= r0 + SEG)
    in_band = mask & (din > r0) & (din <= r0 + SEG)
    return lab, loops, out_band, in_band


def surface(fr, piece, win):
    """log likelihood of each integer displacement (dx, dy) in win for the piece, with a free gain.
    Displacements that would read outside the previous frame are -inf (the window is never clipped,
    so all pieces share one grid)."""
    ys, xs = np.nonzero(piece)
    if len(xs) < 6:
        return None
    (dx0, dx1), (dy0, dy1) = win
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = max(-min(dx0, dy0, 0), dx1, dy1, 0) + 2
    prev = cv2.copyMakeBorder(fr.prev, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    inside = cv2.copyMakeBorder(np.ones((H_, W_), np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    X0, X1, Y0, Y1 = x0 + dx0 + pad, x1 + dx1 + pad, y0 + dy0 + pad, y1 + dy1 + pad
    tpl = fr.cur[y0:y1, x0:x1]
    m1 = piece[y0:y1, x0:x1].astype(np.float32)
    m = np.repeat(m1[..., None], 3, 2)
    img = prev[Y0:Y1, X0:X1]
    t = tpl * m
    s_cc = float((t * t).sum())
    s_cp = cv2.matchTemplate(img, t, cv2.TM_CCORR)
    s_pp = cv2.matchTemplate(img * img, m, cv2.TM_CCORR)
    seen = cv2.matchTemplate(inside[Y0:Y1, X0:X1], m1, cv2.TM_CCORR)
    sse = s_cc - s_cp ** 2 / np.maximum(s_pp, 1e-6)  # best gain per displacement
    ll = -sse / (2 * 2 * fr.sigma ** 2) / fr.A
    ll = np.where((seen >= m1.sum() - 0.5) & np.isfinite(ll), ll, -np.inf)
    if not np.isfinite(ll).any():
        return None
    return dict(ll=ll, dx=np.arange(dx0, dx1 + 1), dy=np.arange(dy0, dy1 + 1), n=len(xs) * 3)


def at(surf, dx, dy, tol=1):
    """log of the mean likelihood over displacements within tol px of (dx, dy)."""
    ix = np.nonzero(np.abs(surf['dx'] - dx) <= tol + 0.5)[0]
    iy = np.nonzero(np.abs(surf['dy'] - dy) <= tol + 0.5)[0]
    if len(ix) == 0 or len(iy) == 0:
        return -np.inf
    return logmeanexp(surf['ll'][iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1])


def posterior(surf):
    p = np.exp(surf['ll'] - surf['ll'][np.isfinite(surf['ll'])].max())
    p = np.nan_to_num(p)
    p = cv2.blur(p.astype(np.float32), (3, 3), borderType=cv2.BORDER_CONSTANT)  # +-1 px: parts deform
    tot = float(p.sum())
    return p / tot if tot > 0 and np.isfinite(tot) else np.full_like(p, 1.0 / p.size)


def on_post(surf, post):
    """log sum_d post(d) L(d): the piece moves the way another piece (posterior post) moves."""
    fin = np.isfinite(surf['ll'])
    if not fin.any():
        return -np.inf
    m = surf['ll'][fin].max()
    if post.shape != surf['ll'].shape:
        return -np.inf
    tot = float(np.nansum(post * np.where(fin, np.exp(surf['ll'] - m), 0.0)))
    return float(m + math.log(max(tot, 1e-300)))


def check(d, world, k, mask_prev, mask_cur, fr=None):
    fr = fr or Frame(d, world, k)
    lab, loops, out_band, in_band = patches(mask_cur, fr.r0)
    v, u = np.mgrid[0:H_, 0:W_]
    # the window: background's and object's displacements (flow inside the outline; centroid shift), +-4
    bdx, bdy = fr.bsx - u, fr.bsy - v
    fsx, fsy, _ = fr.flow
    ins = mask_cur & np.isfinite(fsx)
    cands = [(float(np.median(bdx[mask_cur])), float(np.median(bdy[mask_cur])))]
    if ins.any():
        cands.append((float(np.median((fsx - u)[ins])), float(np.median((fsy - v)[ins]))))
    yp, xp = np.nonzero(mask_prev)
    yc, xc = np.nonzero(mask_cur)
    cands.append((xp.mean() - xc.mean(), yp.mean() - yc.mean()))
    cx, cy = np.array(cands).T
    margin = 4  # px around the candidates: the deformation / perspective spread of parts
    win = ((int(math.floor(cx.min())) - margin, int(math.ceil(cx.max())) + margin),
           (int(math.floor(cy.min())) - margin, int(math.ceil(cy.max())) + margin))
    segs = [sg for loop in loops for sg in loop]
    S_in, S_out = {}, {}
    for sg in segs:
        S_in[sg] = surface(fr, in_band & (lab == sg), win)
        S_out[sg] = surface(fr, out_band & (lab == sg), win)
    posts = {sg: posterior(s) for sg, s in S_in.items() if s is not None}
    if not posts:
        return dict(findings=[], undetermined='no inside patches', fr=fr)
    # the object: mixture of its inside patches
    shape = next(iter(posts.values())).shape
    mix = sum(p for p in posts.values() if p.shape == shape) / len(posts)
    def bg_at(sg, side):
        piece = (in_band if side == 'in' else out_band) & (lab == sg)
        return float(np.median(bdx[piece])), float(np.median(bdy[piece]))
    e_out, e_in, own = {}, {}, {}
    rel = []  # can the two motions be told apart at all?
    for sg in segs:
        so, si = S_out.get(sg), S_in.get(sg)
        e_out[sg] = e_in[sg] = 0.0
        if so is not None and sg in posts:
            Lb = at(so, *bg_at(sg, 'out'))
            Li = on_post(so, posts[sg])
            Lf = logmeanexp(so['ll'])
            e_out[sg] = Li - max(Lb, Lf)
            own[('out', sg)] = Lf - max(Lb, Li)
        if si is not None:
            Lb = at(si, *bg_at(sg, 'in'))
            Lo = on_post(si, mix)
            Lf = logmeanexp(si['ll'])
            e_in[sg] = Lb - max(Lo, Lf)
            own[('in', sg)] = Lf - max(Lb, Lo)
            rel.append(Lo - Lb)
    findings = []
    for name, vals, band, kind in (('outside', e_out, out_band, 'left out: moves with it'),
                                   ('inside', e_in, in_band, 'taken in: stays with background')):
        for loop in loops:
            for gain, members in V4.best_runs(vals, loop):
                findings.append(dict(kind=kind, side=name, gain=gain, segs=len(members), px=band & np.isin(lab, members)))
    for side, band in (('out', out_band), ('in', in_band)):
        vals = {sg: own.get((side, sg), 0.0) for sg in segs}
        for loop in loops:
            for gain, members in V4.best_runs(vals, loop):
                findings.append(dict(kind='another motion here', side='outside' if side == 'out' else 'inside', gain=gain,
                                     segs=len(members), px=band & np.isin(lab, members)))
    for f in findings:
        f['n'] = int(f['px'].sum())
    # undetermined: the object's motion is not told apart from the background's anywhere on the outline
    evidence = float(np.sum(np.abs(rel))) if rel else 0.0
    und = None if evidence > math.log(max(len(segs) ** 2, 2)) else 'object and background move alike in this pair'
    return dict(findings=findings, undetermined=und, fr=fr, win=win, cands=cands)


FILL = {'left out: moves with it': (255, 255, 0), 'taken in: stays with background': (0, 140, 255)}
LEGEND = ['white line: true outline (scoring only)   magenta line: the outline being checked',
          'cyan: left out, moves with it   orange: taken in, stays with background   black/white stripes: another motion here']


def panel(d, k, mask, res, truth, title, size=360):
    img = cv2.cvtColor(np.asarray(d['noisy'][k]), cv2.COLOR_RGB2BGR).copy()
    o = img.copy()
    stripes = ((np.add.outer(np.arange(H_), np.arange(W_)) // 3) % 2).astype(bool)
    for f in res['findings']:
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
    s = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:crop.shape[0], :crop.shape[1]] = crop
    lines = [(title, (255, 255, 255))]
    if res['findings']:
        lines.append((f'DETECTOR: FAIL - {len(res["findings"])} problem(s)', (80, 80, 255)))
        for f in sorted(res['findings'], key=lambda f: -f['gain'])[:4]:
            where = {'outside': 'just outside', 'inside': 'just inside'}[f['side']]
            lines.append((f' - {f["kind"]} ({where} {f["segs"]} stretch(es), {f["n"]} px, net {f["gain"]:.0f} nats)', (210, 210, 210)))
    elif res['undetermined']:
        lines.append((f'DETECTOR: UNDETERMINED - {res["undetermined"]}', (0, 220, 255)))
    else:
        lines.append(('DETECTOR: PASS - explained', (80, 255, 80)))
    cover = (mask & truth).sum() / max(1, truth.sum())
    extra = (mask & ~truth).sum() / max(1, mask.sum())
    lines.append((f'truth, for scoring only: cover {cover:.2f}  extra {extra:.2f}', (150, 150, 150)))
    head = np.zeros((10 + 15 * len(lines), size, 3), np.uint8)
    for i, (t, col) in enumerate(lines):
        cv2.putText(head, t, (4, 13 + 15 * i), 0, 0.33, col, 1)
    return np.vstack([head, canvas])


def main():
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == '--all':
        which = sys.argv[2]
        for world in sys.argv[3:]:
            d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
            inp = Inputs(d, world)
            tg = int(d['target_geom'])
            for k in range(2, d['noisy'].shape[0]):
                m = V4.masks_of(d, k, which)
                if m[0].sum() < 50 or m[1].sum() < 50:
                    continue
                res = check(inp, world, k, m[0], m[1])
                truth = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
                cover = (m[1] & truth).sum() / max(1, truth.sum())
                extra = (m[1] & ~truth).sum() / max(1, m[1].sum())
                verdict = 'FAIL' if res['findings'] else 'UNDET' if res['undetermined'] else 'PASS'
                kinds = ';'.join(f'{f["kind"].split(":")[0]}/{f["side"]}/{f["n"]}/{f["gain"]:.0f}' for f in res['findings'])
                print(f'{world}\t{k}\t{which}\t{verdict}\t{cover:.2f}\t{extra:.2f}\t{kinds}', flush=True)
        return
    want = {}
    for a in sys.argv[1:]:
        w, k = a.split(':')
        want.setdefault(w, []).append(int(k))
    for world, ks in want.items():
        d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')
        inp = Inputs(d, world)
        for k in ks:
            truth = V4.masks_of(d, k, 'true')
            fr = None
            rows = []
            for name in ('tracker', 'true'):
                m = V4.masks_of(d, k, name)
                if m[0].sum() < 10 or m[1].sum() < 10:
                    print(world, k, name, 'no outline in one of the two frames')
                    continue
                res = check(inp, world, k, m[0], m[1], fr)
                fr = res['fr']
                summ = '; '.join(f'{f["kind"]} {f["side"]} {f["segs"]}seg {f["n"]}px net{f["gain"]:.0f}' for f in res['findings']) or ('UNDETERMINED' if res['undetermined'] else 'none')
                print(f'{world} {k} {name:7s}: sigma {fr.sigma:.2f} A {fr.A:.1f} blur {fr.blur:.2f} r0 {fr.r0} win {res.get("win")} | {summ}', flush=True)
                rows.append(panel(inp, k, m[1], res, truth[1], f'{world} frame {k}: {"current tracker" if name == "tracker" else "true"} outline'))
            if rows:
                h = max(r.shape[0] for r in rows)
                img = np.hstack([np.pad(r, ((0, h - r.shape[0]), (0, 6), (0, 0))) for r in rows])
                leg = np.zeros((10 + 15 * len(LEGEND), img.shape[1], 3), np.uint8)
                for i, t in enumerate(LEGEND):
                    cv2.putText(leg, t, (4, 13 + 15 * i), 0, 0.33, (200, 200, 200), 1)
                cv2.imwrite(str(OUT / f'{world}_f{k}.png'), np.vstack([img, leg]))


if __name__ == '__main__':
    main()
