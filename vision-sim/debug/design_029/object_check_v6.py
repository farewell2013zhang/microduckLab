"""Detector v6: edges first (edge_motion3), plus floor layers (shadows, reflections).

Question: is this target outline explained between frames t-1 and t; if not, where and what kind.
Only sensors.Inputs reaches the check; truth only draws the white outline and the scores.

Per frame pair (independent of the outline):
  edge motion   every reliable edge: moving / still / not seen / not found, delta and its error
  floor memory  the floor as seen over past frames (median, valid where the views agree)
Per outline:
  object motion fitted on the outline's own pixels (object_check_v4.object_motion); its predicted
                normal displacement at any edge; the spread of the outline edges about it is measured
                (parts of one object move a little differently)
  stretches     the outline in SEG px pieces; every edge near the outline is assigned to its nearest
                stretch and to a zone: ON the outline (within the edge blend), INSIDE, or OUTSIDE (up
                to the object's own radius away)
  evidence      per edge, log likelihood ratios between: still (floor or any distance), moves with the
                object, moves otherwise (uniform over the reach)
                ON:      still vs object       -> 'outline on a background edge'
                INSIDE:  still vs object       -> 'taken in: stays with background'
                OUTSIDE: object vs still       -> 'left out: moves with it'  (unless a floor layer)
                         other vs both         -> 'another motion here'
  floor layer   an outside edge on the floor whose two sides are the floor memory times a gain plus
                an offset (shadow, reflection) rather than an object's own appearance: log BF; such
                edges are explained (not counted); on a plain floor the comparison is a tie
  runs          contiguous stretches whose summed evidence pays ln(L^2) (which run was picked)
  undetermined  the object's motion is within the edge localisation error of the background's for
                most of the outline: nothing can be claimed from this pair

  python debug/design_029/object_check_v6.py world:frame [...]          -> debug/design_029/v6/*.png
  python debug/design_029/object_check_v6.py --all true|tracker world ... -> one line per frame pair
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'debug/design_027a4'))
import edge_motion as EM  # noqa: E402
import edge_motion3 as E3  # noqa: E402
import object_check_v1 as V1  # noqa: E402
import object_check_v2 as V2  # noqa: E402
import object_check_v4 as V4  # noqa: E402
import object_check_v5 as V5  # noqa: E402
from scipy_free import norm_cdf  # noqa: E402
from sensors import Inputs  # noqa: E402

OUT = Path(__file__).parent / 'v6'
H_, W_ = 360, 640
SEG = 8  # px per stretch: the report's resolution (declared)
REACH = 40
OUTLINE_ANGLE = 15.0  # deg: sd of a digitised outline's normal (declared)
MISMATCH = 0.05  # share of wrong matches (measured: background edges wrongly 'moving' 0.6-4.5 % on the 7 frames)


class Pair:
    """Everything about the frame pair that does not depend on the outline."""

    def __init__(self, d, world, k):
        self.d, self.world, self.k = d, world, k
        self.fr = V5.Frame(d, world, k)
        self.fr.world = world
        self.em = E3.edge_motion(self.fr, d, k, REACH)
        self.mem, self.n_mem = V2.floor_memory(d, k)
        s0x, s0y, _, _ = EM.static_family(self.fr, d, k)
        xs, ys = self.em['xs'], self.em['ys']
        self.qx, self.qy = s0x[ys, xs], s0y[ys, xs]


def floor_layer_bf(pair, idx, side=None):
    """log BF 'a layer on the floor (memory x gain + offset, per side)' vs 'an object's own look (a
    constant per side)' for the edges idx, from the pixels within 4 px on both sides. NaN where the
    floor memory is not valid."""
    em, cur, mem = pair.em, pair.fr.cur, pair.mem
    out = np.full(len(idx), np.nan)
    if mem is None:
        return out
    offs = np.concatenate([np.arange(-4, -1 + 1e-6, 1.0), np.arange(1, 4 + 1e-6, 1.0)]).astype(np.float32)
    var = pair.fr.sigma ** 2 * (1 + math.pi / (2 * max(pair.n_mem, 1)))
    for o, i in enumerate(idx):
        x, y, nx, ny = em['xs'][i], em['ys'][i], em['n'][i, 0], em['n'][i, 1]
        px = np.clip(np.rint(x + offs * nx).astype(int), 0, W_ - 1)
        py = np.clip(np.rint(y + offs * ny).astype(int), 0, H_ - 1)
        I, F = cur[py, px], mem[py, px]
        if not np.isfinite(F).all():
            continue
        ll_l = ll_o = 0.0
        sels = (offs < 0, offs > 0) if side is None else ((offs * side[o]) > 0,)  # side: +1 / -1 along n
        for sel in sels:
            Fi, Ii = F[sel].reshape(-1), I[sel].reshape(-1)
            X = np.stack([Fi, np.ones_like(Fi)], 1)
            c, *_ = np.linalg.lstsq(X, Ii, rcond=None)
            r_l = float(((Ii - X @ c) ** 2).sum())
            r_o = float(((Ii - Ii.mean()) ** 2).sum())
            n = Ii.size
            ll_l += -r_l / (2 * var) - 0.5 * 2 * math.log(n)  # 2 parameters (BIC)
            ll_o += -r_o / (2 * var) - 0.5 * 1 * math.log(n)
        out[o] = ll_l - ll_o
    return out


def object_motion_edges(xs, ys, n, delta, sig, qx, qy, use):
    """Predicted normal displacement (relative to s0) of every edge under the object's motion fitted
    on the edges `use`. Returns zeros of the right length if there are too few."""
    i = np.nonzero(use & np.isfinite(delta))[0]
    if len(i) < 6:
        return np.full(len(xs), np.nan)
    xc, yc = xs[i].mean(), ys[i].mean()
    def design(idx, affine):
        nx, ny = n[idx, 0], n[idx, 1]
        cols = [nx, ny]
        if affine:
            dx, dy = xs[idx] - xc, ys[idx] - yc
            cols += [nx * dx, nx * dy, ny * dx, ny * dy]
        return np.stack(cols, 1)
    target = delta[i] - ((xs[i] - qx[i]) * n[i, 0] + (ys[i] - qy[i]) * n[i, 1])  # = n . (source offset)
    best = None
    for affine, kpar in ((False, 2), (True, 6)):
        if len(i) < 3 * kpar:
            continue
        X = design(i, affine)
        w = 1.0 / sig[i] ** 2
        c = np.zeros(kpar)
        for _ in range(10):
            r = (target - X @ c) / sig[i]
            hub = np.where(np.abs(r) <= 1.345, 1.0, 1.345 / np.maximum(np.abs(r), 1e-9))
            ww = w * hub
            c = np.linalg.lstsq(X * np.sqrt(ww)[:, None], target * np.sqrt(ww), rcond=None)[0]
        r = (target - X @ c) / sig[i]
        rho = np.where(np.abs(r) <= 1.345, 0.5 * r ** 2, 1.345 * np.abs(r) - 0.5 * 1.345 ** 2)
        cost = float(rho.sum()) + 0.5 * kpar * math.log(len(i))
        if best is None or cost < best[0]:
            best = (cost, affine, c)
    _, affine, c = best
    allx = np.arange(len(xs))
    return design(allx, affine) @ c + ((xs - qx) * n[:, 0] + (ys - qy) * n[:, 1])


def check(pair, mask_prev, mask_cur):
    d, k, em, fr = pair.d, pair.k, pair.em, pair.fr
    xs, ys, n, delta, sig = em['xs'], em['ys'], em['n'], em['delta'], em['sig']
    usable = np.isin(em['state'], ('moving', 'still'))
    # zones
    r_e = int(math.ceil(2 * fr.blur)) + 1
    lab, loops, _, dout, din = V4.outline_segments(mask_cur, SEG)
    dist_out, dist_in = dout[ys, xs], din[ys, xs]
    inside_px = mask_cur[ys, xs]
    on = np.where(inside_px, dist_in, dist_out) <= r_e
    # object motion from the outline's own edges: each ON edge's measured normal displacement is the
    # normal component of where the object's motion puts it, delta_i = n_i . (A p_i + b - s0_i).
    # Translation (2 parameters) or affine (6), robust (Huber) least squares, chosen by BIC.
    d_obj = object_motion_edges(xs, ys, n, delta, sig, pair.qx, pair.qy, on & usable)
    radius = math.sqrt(mask_cur.sum() / math.pi)
    outside = ~inside_px & ~on & (dist_out <= radius)
    inside = inside_px & ~on
    seg_of = lab[ys, xs]
    # Is an ON edge the outline's own edge? Its normal should be the outline's normal: angle error
    # Gaussian, OUTLINE_ANGLE sd (a digitised outline's normal over a few px, declared); an unrelated
    # edge (one ending at the outline, a T-junction) has any angle. Posterior weight, prior 1/2.
    sd_map = cv2.distanceTransform((~mask_cur).astype(np.uint8), cv2.DIST_L2, 3) - cv2.distanceTransform(mask_cur.astype(np.uint8), cv2.DIST_L2, 3)
    gyo, gxo = np.gradient(cv2.GaussianBlur(sd_map, (5, 5), 0))
    onx, ony = gxo[ys, xs], gyo[ys, xs]
    onn = np.maximum(np.hypot(onx, ony), 1e-6)
    ang = np.arccos(np.clip(np.abs(onx / onn * n[:, 0] + ony / onn * n[:, 1]), 0, 1))
    sa = math.radians(OUTLINE_ANGLE)
    p_b = 2 * np.exp(-0.5 * (ang / sa) ** 2) / (math.sqrt(2 * math.pi) * sa)  # half-normal on [0, pi/2]
    p_u = 1 / (math.pi / 2)
    w_on = p_b / (p_b + p_u)
    # deformation spread: robust spread of the ON edges' deltas about the object's prediction
    sel = on & usable
    s_def = 1.4826 * float(np.median(np.abs(delta[sel] - d_obj[sel]))) if sel.sum() >= 10 else 0.5
    s_obj = np.sqrt(sig ** 2 + s_def ** 2)
    # likelihoods per edge
    a_n = em['a_n']
    lo, hi = np.minimum(0, a_n * EM.RHO_MAX), np.maximum(0, a_n * EM.RHO_MAX)
    span = np.maximum(np.abs(a_n) * EM.RHO_MAX, 1e-6)
    dl = np.nan_to_num(delta)
    p_int = (norm_cdf((hi - dl) / sig) - norm_cdf((lo - dl) / sig)) / span
    p_int = np.where(np.abs(a_n) * EM.RHO_MAX < sig, np.exp(-0.5 * (dl / sig) ** 2) / (math.sqrt(2 * math.pi) * sig), p_int)
    fpos = (fr.bsx[ys, xs] - pair.qx) * n[:, 0] + (fr.bsy[ys, xs] - pair.qy) * n[:, 1]
    K = d['K']
    P, R = V5.camera(pair.world, k)
    x_, y_ = (xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1]
    ray = np.stack([x_, -y_, -np.ones_like(x_)], -1) @ R.T
    with np.errstate(divide='ignore', invalid='ignore'):
        on_floor = (0.0 - P[2]) / ray[:, 2] > 0
    sf = np.sqrt(sig ** 2 + (0.03 * np.abs(fpos)) ** 2)
    p_fl = np.where(on_floor, np.exp(-0.5 * ((dl - fpos) / sf) ** 2) / (math.sqrt(2 * math.pi) * sf), 0.0)
    # every measurement may be a wrong match (another peak taken): probability MISMATCH, then it is
    # anywhere in the reach. This bounds what a single wrong edge can say.
    u = 1.0 / (2 * REACH)
    p_obj = np.exp(-0.5 * ((dl - np.nan_to_num(d_obj)) / s_obj) ** 2) / (math.sqrt(2 * math.pi) * s_obj)
    l_still = np.log((1 - MISMATCH) * (p_int + p_fl) / 2 + MISMATCH * u)
    l_obj = np.log((1 - MISMATCH) * p_obj + MISMATCH * u)
    l_other = math.log(u)
    # The strip the outline swept between the frames: there the background was covered or uncovered
    # and its edges end at the moving boundary (they slide with it). Edges closer to the outline than the
    # object's normal motion relative to the background (plus the edge blend) carry no evidence.
    rel = np.abs(np.nan_to_num(d_obj) - np.where(on_floor, fpos, 0.0))
    near = np.where(inside_px, dist_in, dist_out)
    swept = near <= rel + r_e
    inside = inside & ~swept
    outside = outside & ~swept
    # can this pair tell the object from the background at all? (ON edges: object vs still)
    sep = l_obj - l_still
    told = float(np.abs(sep[on & usable]).sum()) if (on & usable).any() else 0.0
    nseg = sum(len(l) for l in loops)
    undetermined = told <= math.log(max(nseg * nseg, 2))
    # floor layers among outside edges that look like moving with the object
    cand = np.nonzero(outside & usable & (l_obj > l_still))[0]
    layer = np.zeros(len(xs), bool)
    if len(cand):
        bf = floor_layer_bf(pair, cand)
        layer[cand[np.nan_to_num(bf, nan=-1) > 0]] = True
    # an ON edge whose outer side is a floor layer (the object's own shadow or reflection touching it)
    # moves neither like the object nor like the floor: not evidence that the outline is on background
    on_c = np.nonzero(on & usable)[0]
    contact = np.zeros(len(xs), bool)
    if len(on_c):
        # only the side away from the object (outward along the outline's normal) is tested
        out_sign = np.sign(onx[on_c] / onn[on_c] * n[on_c, 0] + ony[on_c] / onn[on_c] * n[on_c, 1])
        bfc = floor_layer_bf(pair, on_c, side=out_sign)
        contact[on_c[np.nan_to_num(bfc, nan=-1) > 0]] = True
    findings = []
    ev_on = w_on * (l_still - l_obj)
    zones = (('on', on & ~contact, 'outline on a background edge', ev_on),
             ('inside', inside, 'taken in: stays with background', l_still - l_obj),
             ('outside', outside & ~layer, 'left out: moves with it', l_obj - np.maximum(l_still, l_other)),
             ('outside', outside & ~layer, 'another motion here', l_other - np.maximum(l_still, l_obj)))
    if not undetermined:
        for side, zone, kind, ev in zones:
            vals = {}
            for loop in loops:
                for sg in loop:
                    m = zone & usable & (seg_of == sg)
                    vals[sg] = float(ev[m].sum()) if m.any() else 0.0
            for loop in loops:
                for gain, members in V4.best_runs(vals, loop):
                    m = zone & usable & np.isin(seg_of, members)
                    findings.append(dict(kind=kind, side=side, gain=gain, segs=len(members), idx=np.nonzero(m)[0]))
    whole = V4.shadow_bf(fr.cur, pair.mem, pair.n_mem, mask_cur, fr.sigma, fr.A) if pair.mem is not None else None
    return dict(findings=findings, undetermined=undetermined, layer=np.nonzero(layer)[0], whole=whole, s_def=s_def,
                on=on, inside=inside, outside=outside, l_obj=l_obj, l_still=l_still, told=told)


COL = {'outline on a background edge': (0, 140, 255), 'taken in: stays with background': (0, 140, 255),
       'left out: moves with it': (255, 255, 0), 'another motion here': (255, 255, 255)}
LEGEND = ['white thin line: true outline (scoring only)   magenta line: the outline being checked',
          'dots on edges: cyan = moves with the object but left out, orange = still (background) on/inside the outline,',
          'white = moves some other way, grey = explained as a shadow/reflection layer on the floor']


def panel(pair, mask, res, truth, title, size=380):
    d, k, em = pair.d, pair.k, pair.em
    img = cv2.cvtColor(np.asarray(d['noisy'][k]), cv2.COLOR_RGB2BGR).copy()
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
    def dot(i, col):
        cv2.circle(crop, (int((em['xs'][i] - x0 + 0.5) * s), int((em['ys'][i] - y0 + 0.5) * s)), max(1, int(s / 2)), col, -1)
    for i in res['layer']:
        dot(i, (128, 128, 128))
    for f in res['findings']:
        for i in f['idx']:
            dot(i, COL[f['kind']])
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:crop.shape[0], :crop.shape[1]] = crop
    lines = [(title, (255, 255, 255))]
    real = res['findings']
    if res['whole'] is not None and res['whole'] > 0:
        lines.append((f'DETECTOR: FAIL - the outline is consistent with a shadow on the floor (log BF {res["whole"]:.0f})', (80, 80, 255)))
    if real:
        lines.append((f'DETECTOR: FAIL - {len(real)} problem(s)', (80, 80, 255)))
        for f in sorted(real, key=lambda f: -f['gain'])[:4]:
            lines.append((f' - {f["kind"]} ({f["segs"]} stretch(es), {len(f["idx"])} edge px, net {f["gain"]:.0f} nats)', (210, 210, 210)))
    elif res['undetermined']:
        lines.append(('DETECTOR: UNDETERMINED - object and background move alike in this pair', (0, 220, 255)))
    elif not (res['whole'] is not None and res['whole'] > 0):
        lines.append(('DETECTOR: PASS - explained', (80, 255, 80)))
    if len(res['layer']):
        lines.append((f' - explained as a floor layer (shadow/reflection): {len(res["layer"])} edge px', (170, 170, 170)))
    cover = (mask & truth).sum() / max(1, truth.sum())
    extra = (mask & ~truth).sum() / max(1, mask.sum())
    lines.append((f'truth, for scoring only: cover {cover:.2f}  extra {extra:.2f}', (150, 150, 150)))
    head = np.zeros((10 + 15 * len(lines), size, 3), np.uint8)
    for i, (t, col) in enumerate(lines):
        cv2.putText(head, t, (4, 13 + 15 * i), 0, 0.33, col, 1)
    return np.vstack([head, canvas])


def verdict(res):
    if res['findings'] or (res['whole'] is not None and res['whole'] > 0):
        return 'FAIL'
    return 'UNDET' if res['undetermined'] else 'PASS'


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
                pair = Pair(inp, world, k)
                res = check(pair, m[0], m[1])
                truth = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
                cover = (m[1] & truth).sum() / max(1, truth.sum())
                extra = (m[1] & ~truth).sum() / max(1, m[1].sum())
                kinds = ';'.join(f'{f["kind"].split(":")[0]}/{len(f["idx"])}/{f["gain"]:.0f}' for f in res['findings'])
                wh = '' if res['whole'] is None else f'{res["whole"]:.0f}'
                print(f'{world}\t{k}\t{which}\t{verdict(res)}\t{cover:.2f}\t{extra:.2f}\t{wh}\t{kinds}', flush=True)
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
            pair = Pair(inp, world, k)
            rows = []
            for name in ('tracker', 'true'):
                m = V4.masks_of(d, k, name)
                if m[0].sum() < 10 or m[1].sum() < 10:
                    print(world, k, name, 'no outline in one of the two frames')
                    continue
                res = check(pair, m[0], m[1])
                summ = '; '.join(f'{f["kind"]} {f["side"]} {f["segs"]}seg {len(f["idx"])}e net{f["gain"]:.0f}' for f in res['findings'])
                print(f'{world} {k} {name:7s}: {verdict(res)} | told {res["told"]:.0f} s_def {res["s_def"]:.2f} layer {len(res["layer"])} whole {res["whole"] if res["whole"] is None else round(res["whole"])} | {summ}', flush=True)
                rows.append(panel(pair, m[1], res, truth[1], f'{world} frame {k}: {"current tracker" if name == "tracker" else "true"} outline'))
            if rows:
                h = max(r.shape[0] for r in rows)
                img = np.hstack([np.pad(r, ((0, h - r.shape[0]), (0, 6), (0, 0))) for r in rows])
                leg = np.zeros((10 + 15 * len(LEGEND), img.shape[1], 3), np.uint8)
                for i, t in enumerate(LEGEND):
                    cv2.putText(leg, t, (4, 13 + 15 * i), 0, 0.33, (200, 200, 200), 1)
                cv2.imwrite(str(OUT / f'{world}_f{k}.png'), np.vstack([img, leg]))


if __name__ == '__main__':
    main()
