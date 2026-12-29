"""Detector v3 (design 029d, sections 5a/5b): is this outline explained across frames t-1 -> t, and if
not, roughly where and what kind of problem. The detector does not produce a corrected outline; that
is the search's job.

Changes from v2:
 1. Evidence is summed along the outline, not over colour regions: the outline is cut into segments
    of 2 l = 8 px (two independent-sample lengths) and each segment gets a strip just outside and just
    inside it, beyond the edge blend. Runs of neighbouring segments are tested together, so a missed
    corner (a few segments) and a missed half (many) are both found; a run counts when its evidence
    pays for stating its outline (chain code, ln 3 nats per boundary step).
 2. Each finding says what kind it is:
      'moves with it'       outside, the object's motion explains it, and explains it fully (its
                            residual is within noise)
      'stays with bg'       inside, the background's motion explains it fully
      'unexplained change'  neither the object's nor the background's motion explains it: something
                            else is moving, covering or uncovering here (e.g. part of a moving thing
                            that is in no outline); the detector says so instead of pinning it on
                            the object it checks
      'its shadow'          outside, on the floor, darker than the floor memory by one factor (v2)
 3. The whole outline is also tested as a shadow on the floor (v2).

Inputs only through sensors.Inputs. Truth only to draw the white outline and the scores.

  python debug/design_029/object_check_v3.py world:frame [...]  -> debug/design_029/v3/*.png
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import object_check_v1 as V1  # noqa: E402
import object_check_v2 as V2  # noqa: E402
from sensors import Inputs  # noqa: E402

OUT = Path(__file__).parent / 'v3'
SEG = 8  # px of outline per segment: 2 x the independent-sample length 3.9 px
STRIP = 8  # px wide strip on each side, beyond the edge blend (one segment square)
LN3 = math.log(3)


def evidence(d, k, mask_prev, mask_cur):
    """Per pixel: log LR 'moves with the object' vs 'moves with the background', and each model's
    normalised squared residual (chi^2 per pixel, 3 channels)."""
    cur = d['noisy'][k].astype(np.float32)
    prev = d['noisy'][k - 1].astype(np.float32)
    rim_px = V2.rim_width(cur, mask_cur, 3.0)
    V1.RIM_PX[0] = rim_px
    P, R, _ = V1.fit_camera(d, k, mask_prev | mask_cur)
    bg = V1.predict_background(d, k, P, R)
    rb = cur - bg
    sigma = float(np.median(np.abs(rb[bg[..., 0] >= 0]))) / 0.6745 / math.sqrt(2) + 1e-3
    W = V1.object_motion(prev, cur, mask_prev, mask_cur, sigma)
    ob = cv2.warpPerspective(prev, W, (640, 360), borderValue=-1)
    ro = cur - ob
    valid = (bg[..., 0] >= 0) & (ob[..., 0] >= 0)
    gy, gx = np.gradient(cv2.GaussianBlur(cur.mean(2), (3, 3), 0))
    var = 2 * sigma ** 2 + (np.hypot(gx, gy) * 0.5) ** 2
    chi_b = (rb ** 2).sum(2) / var
    chi_o = (ro ** 2).sum(2) / var
    llr = np.clip(np.where(valid, (chi_b - chi_o) / 2, 0.0), -50, 50)
    # revealed by this object's own motion (camera motion from the images, widened by the blend)
    kr = np.ones((2 * rim_px + 1, 2 * rim_px + 1), np.uint8)
    shadowed = V1.predict_background(d, k, P, R, prev=mask_prev.astype(np.float32)) > 0
    was = cv2.dilate(shadowed.astype(np.uint8), kr).astype(bool) & ~mask_cur
    def rim(m):
        m = m.astype(np.uint8)
        return cv2.dilate(m, kr).astype(bool) & ~cv2.erode(m, kr).astype(bool)
    moved = cv2.warpPerspective(mask_prev.astype(np.float32), W, (640, 360)) > 0.5
    silent = was | rim(mask_cur) | rim(moved) | ~valid
    return dict(llr=np.where(silent, 0.0, llr), chi_b=chi_b, chi_o=chi_o, silent=silent, sigma=sigma,
                rim=rim_px, W=W, ob=ob, bg=bg)


def segments(mask):
    """Outline cut into SEG-px pieces; every pixel near the outline labelled by its nearest piece,
    and on which side (inside / outside)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    seed = np.zeros(mask.shape, np.int32)
    loops = []
    n = 0
    for c in cs:
        pts = c[:, 0]
        m = max(1, int(round(len(pts) / SEG)))
        ids = []
        for i in range(m):
            n += 1
            for x, y in pts[i * len(pts) // m:(i + 1) * len(pts) // m]:
                seed[y, x] = n
            ids.append(n)
        loops.append(ids)
    _, near = cv2.distanceTransformWithLabels((seed == 0).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(near.max() + 1, np.int32)
    ys, xs = np.nonzero(seed)
    lut[near[ys, xs]] = seed[ys, xs]
    lab = lut[near]
    dout = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    din = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    return lab, loops, dout, din


def runs(values, loop):
    """Best contiguous runs (cyclic) along one outline loop: each run maximises its total evidence minus
    the cost of stating it. Returns disjoint runs with net gain > 0, best first."""
    found = []
    taken = set()
    L = len(loop)
    for _ in range(L):
        best = None
        for s in range(L):
            if loop[s] in taken:
                continue
            tot = 0.0
            for length in range(1, L + 1):
                seg = loop[(s + length - 1) % L]
                if seg in taken:
                    break
                tot += values[seg][0]
                # the run's piece: length segments of SEG px, STRIP deep: perimeter ~ 2 (len SEG + STRIP)
                gain = tot - LN3 * 2 * (length * SEG + STRIP)
                if best is None or gain > best[0]:
                    best = (gain, s, length)
        if best is None or best[0] <= 0:
            break
        _, s, length = best
        members = [loop[(s + j) % L] for j in range(length)]
        taken.update(members)
        found.append((best[0], members))
    return found


def own_motion_moves(d, k, mask_prev, piece, ev):
    """Can this inside piece be a part of the object with a motion of its own (parts of one object
    move differently: the walker's faces scale apart)? Search translations within 3 px of where the
    object's motion puts this part; if one explains the piece as well as the background's motion does
    (within the BIC cost of the two translation parameters), the frames give no evidence that the
    piece stays with the background - a uniform patch fits both."""
    cur = d['noisy'][k].astype(np.float32)
    prev = d['noisy'][k - 1].astype(np.float32)
    ys, xs = np.nonzero(piece)
    c = np.array([xs.mean(), ys.mean(), 1.0])
    src = np.linalg.inv(ev['W']) @ c
    src = src[:2] / src[2]
    dx0, dy0 = c[0] - src[0], c[1] - src[1]  # the object's local displacement at this part
    var = 2 * ev['sigma'] ** 2
    n_eff = max(piece.sum() / 3.9 ** 2, 2)
    bg = ev['bg'][piece]
    okb = bg[:, 0] >= 0
    if okb.sum() < 10:
        return False
    sse_b = float(((cur[piece][okb] - bg[okb]) ** 2).sum()) / okb.sum()
    best = np.inf
    for ddx in range(-3, 4):
        for ddy in range(-3, 4):
            sx, sy = np.rint(xs - dx0 - ddx).astype(int), np.rint(ys - dy0 - ddy).astype(int)
            ok = (sx >= 0) & (sx < 640) & (sy >= 0) & (sy < 360)
            if ok.sum() < 0.9 * len(xs):
                continue
            best = min(best, float(((cur[ys[ok], xs[ok]] - prev[sy[ok], sx[ok]]) ** 2).sum()) / ok.sum())
    # per-pixel mean SSE -> totals over independent samples, in nats
    gap = (best - sse_b) * piece.sum() / (2 * var) / 3.9 ** 2
    return gap <= 0.5 * 2 * math.log(n_eff)


def classify(d, k, px, ev, side):
    """Model comparison on one piece. Returns 'moves with it', 'stays with bg', 'unexplained change',
    or None when the piece is what it should be (outside: background; inside: the object)."""
    cur = d['noisy'][k].astype(np.float32)[px]
    var = 2 * ev['sigma'] ** 2
    n = int(px.sum())
    ys, xs = np.nonzero(px)
    xs_c, ys_c = (xs - xs.mean()) / 50.0, (ys - ys.mean()) / 50.0
    def gained(pred):
        # light on a surface changes smoothly: brightness gain a + b x + c y over the piece (a moving
        # head light, a turning surface), one gain for all channels, fitted by least squares
        p = pred[px]
        ok = p[:, 0] >= 0
        r2 = np.full(n, np.inf)
        if ok.sum() < 4:
            return r2
        X = np.stack([np.ones(ok.sum()), xs_c[ok], ys_c[ok]], 1)
        A = np.concatenate([X * p[ok][:, c:c + 1] for c in range(3)], 0)
        y = cur[ok].T.reshape(-1)
        g, *_ = np.linalg.lstsq(A, y, rcond=None)
        gain = X @ g
        r2[ok] = ((cur[ok] - gain[:, None] * p[ok]) ** 2).sum(1)
        return r2
    r_o, r_b = gained(ev['ob']), gained(ev['bg'])
    # per pixel log likelihood of each motion; a pixel may belong to either (mixture, prior 1/2)
    ll = lambda r2: -r2 / (2 * var) - 1.5 * math.log(2 * math.pi * var)
    l_o, l_b = ll(r_o), ll(r_b)
    l_unif = -3 * math.log(256.0)
    mix = np.logaddexp(l_o, l_b) - math.log(2)
    # one independent sample per 3.9^2 px: scale the sums
    sc = 1 / 3.9 ** 2
    cost = 3 * 0.5 * math.log(max(3 * n, 2))  # the three gain parameters
    S_o, S_b = float(l_o[np.isfinite(l_o)].sum()) * sc - cost, float(l_b[np.isfinite(l_b)].sum()) * sc - cost
    S_mix, S_u = float(mix[np.isfinite(mix)].sum()) * sc - 2 * cost, l_unif * n * sc
    best = max(('o', S_o), ('b', S_b), ('m', S_mix), ('u', S_u), key=lambda t: t[1])[0]
    if best == 'u':
        return 'unexplained change'
    if side == 'outside':
        return 'moves with it' if best in ('o', 'm') and S_o > S_b else None
    return 'stays with bg' if best in ('b', 'm') and S_b > S_o else None


def check(d, k, mask_prev, mask_cur, mem=None, n_mem=0):
    ev = evidence(d, k, mask_prev, mask_cur)
    lab, loops, dout, din = segments(mask_cur)
    r0, r1 = ev['rim'], ev['rim'] + STRIP
    out_strip = (~mask_cur) & (dout > r0) & (dout <= r1)
    in_strip = mask_cur & (din > r0) & (din <= r1)
    llr = ev['llr']
    findings = []
    cur = d['noisy'][k].astype(np.float32)
    for side, strip, sign in (('outside', out_strip, 1.0), ('inside', in_strip, -1.0)):
        vals = {}
        for loop in loops:
            for sgi in loop:
                px = strip & (lab == sgi)
                vals[sgi] = (sign * float(llr[px].sum()), px)
        for loop in loops:
            for gain, members in runs(vals, loop):
                px = np.zeros_like(mask_cur)
                for m in members:
                    px |= vals[m][1]
                px &= ~ev['silent']
                if px.sum() == 0:
                    continue
                # Which explanation fits this piece best: the object's motion, the background's motion
                # (each with one brightness gain for the light changing on it, paying 1/2 ln n for that
                # parameter), or 'nothing here explains it' (colours uniform over the cube). Per pixel
                # the two motions may share the piece (a strip can straddle the true edge), so the motion
                # models are mixtures over the piece's pixels.
                kind = classify(d, k, px, ev, side)
                if kind is None:
                    continue
                if side == 'inside' and kind == 'stays with bg' and own_motion_moves(d, k, mask_prev, px, ev):
                    continue  # a part of this object with a motion of its own (the walker's faces)
                if side == 'outside' and kind == 'moves with it' and mem is not None:
                    bf = V2.shadow_vs_object(cur, mem, n_mem, px, ev['sigma'])
                    if bf is not None and bf[0] > 0 and bf[4] > 3.29:
                        kind = 'its shadow'
                findings.append(dict(kind=kind, side=side, gain=gain, px=px, n=int(px.sum()), segs=len(members)))
    return ev, findings


COLOURS = {'moves with it': (255, 255, 0), 'stays with bg': (0, 128, 255), 'unexplained change': (255, 255, 255),
           'its shadow': (90, 90, 90)}


def panel(d, k, mask, ev, findings, truth, title, outline_is_shadow=None):
    img = cv2.cvtColor(d['noisy'][k], cv2.COLOR_RGB2BGR).copy()
    o = img.copy()
    for f in findings:
        o[f['px']] = COLOURS[f['kind']]
    img = cv2.addWeighted(o, 0.65, img, 0.35, 0)
    for m, col in ((truth, (255, 255, 255)), (mask, (255, 0, 255))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, col, 1)
    ys, xs = np.nonzero(truth | mask)
    r = int(max(np.ptp(ys), np.ptp(xs)) * 0.8) + 30
    cy, cx = int(ys.mean()), int(xs.mean())
    crop = cv2.resize(img[max(0, cy - r):cy + r, max(0, cx - r):cx + r], (380, 300), interpolation=cv2.INTER_NEAREST)
    lines = [(title, (255, 255, 255))]
    real = [f for f in findings if f['kind'] != 'its shadow']
    if outline_is_shadow is not None:
        lines.append((f'DETECTOR: FAIL - this outline is a shadow on the floor (log BF {outline_is_shadow:.0f})', (80, 80, 255)))
    elif not real:
        lines.append(('DETECTOR: PASS - explained', (80, 255, 80)))
    else:
        lines.append((f'DETECTOR: FAIL - {len(real)} problem(s):', (80, 80, 255)))
    for f in sorted(real, key=lambda f: -f['gain'])[:3]:
        where = 'just outside' if f['side'] == 'outside' else 'just inside'
        lines.append((f'  {f["kind"]}: {where}, {f["segs"]} segment(s) ({f["n"]} px), {f["gain"]:.0f} nats', (200, 200, 200)))
    sh = [f for f in findings if f['kind'] == 'its shadow']
    if sh:
        lines.append((f'  explained as its shadow on the floor: {sum(f["n"] for f in sh)} px', (160, 160, 160)))
    cover = (mask & truth).sum() / max(1, truth.sum())
    extra = (mask & ~truth).sum() / max(1, mask.sum())
    lines.append((f'truth (scoring only): cover {cover:.2f}  extra {extra:.2f}', (150, 150, 150)))
    head = np.zeros((14 + 15 * len(lines), 380, 3), np.uint8)
    for i, (s, col) in enumerate(lines):
        cv2.putText(head, s, (4, 13 + 15 * i), 0, 0.35, col, 1)
    return np.vstack([head, crop])


LEGEND = 'cyan: moves with it, left out | orange: inside, stays with background | white: change nothing explains | grey: its shadow'


def main():
    OUT.mkdir(exist_ok=True)
    want = {}
    for a in sys.argv[1:]:
        w, k = a.split(':')
        want.setdefault(w, []).append(int(k))
    for world, ks in want.items():
        d = np.load(ROOT / f'data/seq029/{world}_s{V1.SEEDS[world]}.npz')  # truth: drawing and scores only
        inp = Inputs(d, world)
        tg = int(d['target_geom'])
        for k in ks:
            truth = [(d['seg_id'][j] == tg) & (d['seg_type'][j] == 5) for j in (k - 1, k)]
            mem, n_mem = V2.floor_memory(inp, k)
            rows = []
            for name, masks in (('tracker outline', [d['tracker_mask'][k - 1], d['tracker_mask'][k]]), ('true outline', truth)):
                if masks[0].sum() < 10 or masks[1].sum() < 10:
                    print(world, k, name, 'no outline in one of the two frames')
                    continue
                ev, findings = check(inp, k, masks[0], masks[1], mem, n_mem)
                bf = V2.shadow_vs_object(inp['noisy'][k].astype(np.float32), mem, n_mem, masks[1], ev['sigma'])
                is_sh = bf[0] if bf is not None and bf[0] > 0 and bf[4] > 3.29 else None
                summary = '; '.join(f'{f["kind"]} {f["side"]} {f["segs"]}seg {f["n"]}px {f["gain"]:.0f}' for f in findings) or 'none'
                print(f'{world} {k} {name:15s}: {"SHADOW " if is_sh else ""}findings: {summary}', flush=True)
                rows.append(panel(inp, k, masks[1], ev, findings, truth[1], f'{world} f{k}: {name}', is_sh))
            if rows:
                h = max(r.shape[0] for r in rows)
                rows = [np.pad(r, ((0, h - r.shape[0]), (0, 6), (0, 0))) for r in rows]
                img = np.hstack(rows)
                leg = np.zeros((20, img.shape[1], 3), np.uint8)
                cv2.putText(leg, LEGEND, (4, 14), 0, 0.33, (200, 200, 200), 1)
                cv2.imwrite(str(OUT / f'{world}_f{k}.png'), np.vstack([img, leg]))


if __name__ == '__main__':
    main()
