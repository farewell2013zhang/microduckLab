"""Detector v7: the detector's reasoning on RAFT optical flow (cached by cache_raft.py).

Question: is this target outline explained between frames t-1 and t; if not, where and what kind.
Inputs: sensors.Inputs (images, kinematic camera pose with declared error, intrinsics), the camera
motion fitted on the images (cache_camera.py), RAFT flow of the two images. Truth: drawing/scores only.

Per frame pair (independent of the outline):
  still      a still point at inverse distance rho along its ray came from s(0) + rho t (rho in
             [0, RHO_MAX]); on the floor it came from the floor plane's prediction
  flow       where each pixel came from (RAFT backward); forward-backward disagreement -> the posterior
             that the pixel's flow is valid at all (Rayleigh of two flow errors vs anywhere in the image)
  errors     flow error per texture decile, measured as the RMS about zero of the residual to the
             still point on pixels whose distance does not matter; independent-sample area from the
             residual's autocorrelation; mismatch share = residuals beyond 3.29 sd minus the 0.1 %
             noise alone gives (measured)
Per outline:
  object     robust translation / affine (BIC) fitted to the flow of the inside pixels beyond the edge
             blend; spread about it measured (parts of one object move a little differently)
  stretches  SEG px pieces of the outline; inside band and outside band (to the object's own radius),
             beyond the edge blend and beyond the strip the outline swept between the frames
  per pixel  log likelihoods still / object / other (uniform over the reach), each a mixture with the
             measured mismatch share, weighted by the flow's validity, counted per independent sample
  findings   runs of stretches paying ln(L^2): inside 'taken in: stays with background', outside
             'left out: moves with it' (unless the piece is a floor layer - shadow/reflection: floor
             memory x gain + offset explains it better than its own appearance), outside 'another
             motion here'; 'undetermined' when the inside band cannot tell object from still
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
import edge_ownership as E  # noqa: E402
import object_check_v1 as V1  # noqa: E402
import object_check_v2 as V2  # noqa: E402
import object_check_v4 as V4  # noqa: E402
import object_check_v5 as V5  # noqa: E402
from scipy_free import norm_cdf  # noqa: E402
from sensors import Inputs  # noqa: E402

OUT = Path(__file__).parent / 'v7'
H_, W_ = 360, 640
SEG = 8  # px per stretch: the report's resolution (declared)
REACH = 40  # px: largest motion considered between frames (declared; the fastest scene moves ~38 px)
_RAFT = {}


def raft(world, k):
    if world not in _RAFT:
        _RAFT.clear()
        _RAFT[world] = np.load(ROOT / f'data/seq029/raft_{world}.npz')
    z = _RAFT[world]
    return z['back'][k].astype(np.float32), z['fwd'][k].astype(np.float32)


class Pair:
    def __init__(self, d, world, k):
        self.d, self.world, self.k = d, world, k
        self.cur = d['noisy'][k].astype(np.float32)
        self.prev = d['noisy'][k - 1].astype(np.float32)
        P, R = V5.camera(world, k)
        self.bsx, self.bsy = V4.bg_source(d, k, P, R)
        fr = type('F', (), {})()
        fr.world = world
        s0x, s0y, tx, ty = EM.static_family(fr, d, k)
        self.s0x, self.s0y, self.tx, self.ty = s0x, s0y, tx, ty
        K = d['K']
        v, u = np.mgrid[0:H_, 0:W_].astype(np.float64)
        x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
        ray = np.stack([x, -y, -np.ones_like(x)], -1) @ R.T
        with np.errstate(divide='ignore', invalid='ignore'):
            self.on_floor = (0.0 - P[2]) / ray[..., 2] > 0
        back, fwd = raft(world, k)
        self.fx, self.fy = u + back[0], v + back[1]
        bk = cv2.remap(np.stack([fwd[0], fwd[1]], -1), self.fx.astype(np.float32), self.fy.astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        self.fberr = np.hypot(self.fx + bk[..., 0] - u, self.fy + bk[..., 1] - v)
        # residual to the nearest still point (2D distance to the segment s0 .. s0 + RHO_MAX t)
        ex, ey = self.fx - s0x, self.fy - s0y
        tl2 = tx ** 2 + ty ** 2
        a = np.clip((ex * tx + ey * ty) / np.maximum(tl2, 1e-12), 0, EM.RHO_MAX)
        self.rx, self.ry = ex - a * tx, ey - a * ty
        self.seg_len = np.sqrt(tl2) * EM.RHO_MAX
        # pixel noise and edge blend
        bgpred = cv2.remap(self.prev, self.bsx.astype(np.float32), self.bsy.astype(np.float32), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        seen = bgpred[..., 0] >= 0
        self.sigma = float(np.median(np.abs((self.cur - bgpred)[seen]))) / 0.6745 / math.sqrt(2)
        self.blur = E.camera_blur(self.cur.mean(2).astype(np.float32), self.sigma)
        self.r_e = int(math.ceil(3 * self.blur + 0.5))
        # flow error by texture decile, measured on distance-insensitive pixels with consistent flow
        lam = V4.texture(self.cur, 4.0)
        insens = (self.seg_len < 0.5) & np.isfinite(self.fberr) & (self.fberr < 2.0) & seen
        if insens.sum() < 1000:  # the camera translates: use all pixels with consistent flow
            insens = np.isfinite(self.fberr) & (self.fberr < 2.0) & seen
        q = np.quantile(lam[insens], np.linspace(0, 1, 11))
        c_, s_ = [], []
        r2 = self.rx ** 2 + self.ry ** 2
        for i in range(10):
            sel = insens & (lam >= q[i]) & (lam <= q[i + 1])
            if sel.sum() > 50:
                c_.append(float(np.median(lam[sel])))
                s_.append(math.sqrt(float(np.median(r2[sel])) / 1.386))  # median of chi^2(2) = 1.386
        self.sig_f = np.maximum(np.interp(lam, c_, s_), 0.05)
        z = np.sqrt(r2) / self.sig_f
        self.mismatch = float(max((z[insens] > 3.29 * math.sqrt(2)).mean() - 0.001, 0.001))
        self.A = V4.independent_area(self.rx, insens)
        # validity of each pixel's flow (forward-backward)
        e = np.nan_to_num(self.fberr, nan=1e6)
        s2 = 2 * self.sig_f ** 2
        pv = (e / s2) * np.exp(-e ** 2 / (2 * s2))
        self.w = pv / (pv + 1.0 / math.hypot(H_, W_))
        # floor memory for layers
        self.mem, self.n_mem = V2.floor_memory(d, k)
        # still likelihood per pixel (2D): floor point, or any distance on the segment
        s = self.sig_f
        dfx, dfy = self.fx - self.bsx, self.fy - self.bsy
        p_floor = np.where(self.on_floor, np.exp(-0.5 * (dfx ** 2 + dfy ** 2) / s ** 2) / (2 * math.pi * s ** 2), 0.0)
        along = (ex * tx + ey * ty) / np.maximum(np.sqrt(tl2), 1e-12)
        perp = np.hypot(self.rx, self.ry) if True else None
        L = np.maximum(self.seg_len, 1e-6)
        p_seg_along = (norm_cdf((L - along) / s) - norm_cdf((0 - along) / s)) / L
        p_seg_perp = np.exp(-0.5 * ((ex * ty - ey * tx) / np.maximum(np.sqrt(tl2), 1e-12)) ** 2 / s ** 2) / (math.sqrt(2 * math.pi) * s)
        p_seg = np.where(self.seg_len < s, np.exp(-0.5 * (ex ** 2 + ey ** 2) / s ** 2) / (2 * math.pi * s ** 2), p_seg_along * p_seg_perp)
        self.p_still = (p_floor + p_seg) / 2
        self.u_other = 1.0 / (math.pi * REACH ** 2)


def fit_object(pair, inside):
    """Robust translation / affine (BIC) of the inside pixels' flow sources; returns predicted source
    maps and the measured spread."""
    v, u = np.nonzero(inside & (pair.w > 0.5))
    if len(u) < 20:
        return None
    fx, fy, s = pair.fx[v, u], pair.fy[v, u], pair.sig_f[v, u]
    uc, vc = u.mean(), v.mean()
    best = None
    n_eff = max(len(u) / pair.A, 2)
    for kp in (2, 6):
        X = np.ones((len(u), 1)) if kp == 2 else np.stack([np.ones(len(u)), u - uc, v - vc], 1)
        cx = np.zeros(X.shape[1]); cy = np.zeros(X.shape[1])
        cx[0] = np.median(fx - u); cy[0] = np.median(fy - v)
        for _ in range(10):
            r = np.hypot(fx - u - X @ cx, fy - v - X @ cy) / s
            wt = np.where(r <= 1.345, 1.0, 1.345 / np.maximum(r, 1e-9)) / s ** 2
            sw = np.sqrt(wt)[:, None]
            cx = np.linalg.lstsq(X * sw, (fx - u) * sw[:, 0], rcond=None)[0]
            cy = np.linalg.lstsq(X * sw, (fy - v) * sw[:, 0], rcond=None)[0]
        r = np.hypot(fx - u - X @ cx, fy - v - X @ cy) / s
        rho = np.where(r <= 1.345, 0.5 * r ** 2, 1.345 * r - 0.5 * 1.345 ** 2)
        cost = float(rho.sum()) / pair.A + 0.5 * kp * math.log(n_eff)
        if best is None or cost < best[0]:
            best = (cost, kp, cx, cy)
    _, kp, cx, cy = best
    V, U = np.mgrid[0:H_, 0:W_].astype(np.float64)
    XX = [np.ones_like(U)] if kp == 2 else [np.ones_like(U), U - uc, V - vc]
    ox = U + sum(c * x for c, x in zip(cx, XX))
    oy = V + sum(c * x for c, x in zip(cy, XX))
    res = np.hypot(fx - ox[v, u], fy - oy[v, u])
    spread = 1.4826 * float(np.median(res))
    return ox, oy, spread


def layer_bf(pair, piece):
    """log BF floor layer (memory x gain + offset over the piece) vs the piece's own appearance (its mean)."""
    if pair.mem is None:
        return None
    ok = piece & np.isfinite(pair.mem[..., 0])
    n = int(ok.sum())
    if n < 10:
        return None
    I, F = pair.cur[ok], pair.mem[ok]
    var = pair.sigma ** 2 * (1 + math.pi / (2 * max(pair.n_mem, 1)))
    ll_l = ll_o = 0.0
    for c in range(3):
        X = np.stack([F[:, c], np.ones(n)], 1)
        coef, *_ = np.linalg.lstsq(X, I[:, c], rcond=None)
        ll_l += -float(((I[:, c] - X @ coef) ** 2).sum()) / (2 * var)
        ll_o += -float(((I[:, c] - I[:, c].mean()) ** 2).sum()) / (2 * var)
    n_eff = max(n / pair.A, 2)
    return (ll_l - ll_o) / pair.A - 0.5 * 3 * math.log(n_eff)  # 3 more parameters for the layer (gains)


def check(pair, mask_prev, mask_cur):
    r_e = pair.r_e
    lab, loops, _, dout, din = V4.outline_segments(mask_cur, SEG)
    inside_band = mask_cur & (din > r_e) & (din <= r_e + SEG)
    obj = fit_object(pair, mask_cur & (din > r_e))
    if obj is None:
        return dict(findings=[], undetermined='too few inside pixels with valid flow', whole=None, layers=[])
    ox, oy, spread = obj
    s_o = np.sqrt(pair.sig_f ** 2 + spread ** 2)
    p_obj = np.exp(-0.5 * ((pair.fx - ox) ** 2 + (pair.fy - oy) ** 2) / s_o ** 2) / (2 * math.pi * s_o ** 2)
    eps, u = pair.mismatch, pair.u_other
    l_s = np.log((1 - eps) * pair.p_still + eps * u)
    l_o = np.log((1 - eps) * p_obj + eps * u)
    l_x = math.log(u)
    # the strip swept by the outline: object's displacement relative to the still prediction
    rel = np.hypot(ox - np.where(pair.on_floor, pair.bsx, pair.s0x), oy - np.where(pair.on_floor, pair.bsy, pair.s0y))
    radius = math.sqrt(mask_cur.sum() / math.pi)
    outside_band = (~mask_cur) & (dout > r_e + rel) & (dout <= np.maximum(radius, r_e + rel + SEG))
    inside_band &= ~(din <= r_e + rel)
    w = pair.w / pair.A
    nseg = sum(len(l) for l in loops)
    told = float((w * np.abs(l_o - l_s))[mask_cur & (din > r_e)].sum())
    undetermined = told <= math.log(max(nseg * nseg, 2))
    findings, layers = [], []
    if not undetermined:
        for side, band, kind, ev in (('inside', inside_band, 'taken in: stays with background', l_s - np.maximum(l_o, l_x)),
                                     ('outside', outside_band, 'left out: moves with it', l_o - np.maximum(l_s, l_x)),
                                     ('outside', outside_band, 'another motion here', l_x - np.maximum(l_s, l_o))):
            vals = {sg: float((w * ev)[band & (lab == sg)].sum()) for loop in loops for sg in loop}
            for loop in loops:
                for gain, members in V4.best_runs(vals, loop):
                    px = band & np.isin(lab, members) & (ev > 0)
                    if kind != 'taken in: stays with background':
                        bf = layer_bf(pair, px & pair.on_floor)
                        if bf is not None and bf > 0 and (px & pair.on_floor).sum() >= 0.5 * px.sum():
                            layers.append(dict(px=px, bf=bf))
                            continue
                    findings.append(dict(kind=kind, side=side, gain=gain, segs=len(members), px=px))
    whole = V4.shadow_bf(pair.cur, pair.mem, pair.n_mem, mask_cur, pair.sigma, pair.A) if pair.mem is not None else None
    return dict(findings=findings, undetermined='object and background move alike in this pair' if undetermined else None,
                whole=whole, layers=layers, spread=spread, told=told)


FILL = {'taken in: stays with background': (0, 140, 255), 'left out: moves with it': (255, 255, 0)}
LEGEND = ['white thin line: true outline (scoring only)   magenta line: the outline being checked',
          'cyan: left out, moves with it   orange: taken in, stays with background',
          'black/white stripes: another motion here   grey: explained as a floor layer (shadow / reflection)']


def verdict(res):
    if res['findings'] or (res['whole'] is not None and res['whole'] > 0):
        return 'FAIL'
    return 'UNDET' if res['undetermined'] else 'PASS'


def panel(pair, mask, res, truth, title, size=380):
    img = cv2.cvtColor(np.asarray(pair.d['noisy'][pair.k]), cv2.COLOR_RGB2BGR).copy()
    o = img.copy()
    stripes = ((np.add.outer(np.arange(H_), np.arange(W_)) // 3) % 2).astype(bool)
    for L in res['layers']:
        o[L['px']] = (128, 128, 128)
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
    v = verdict(res)
    if res['whole'] is not None and res['whole'] > 0:
        lines.append((f'DETECTOR: FAIL - the outline is consistent with a shadow on the floor (log BF {res["whole"]:.0f})', (80, 80, 255)))
    if res['findings']:
        lines.append((f'DETECTOR: FAIL - {len(res["findings"])} problem(s)', (80, 80, 255)))
        for f in sorted(res['findings'], key=lambda f: -f['gain'])[:4]:
            lines.append((f' - {f["kind"]} ({f["side"]}, {f["segs"]} stretch(es), {int(f["px"].sum())} px, net {f["gain"]:.0f} nats)', (210, 210, 210)))
    elif v == 'UNDET':
        lines.append((f'DETECTOR: UNDETERMINED - {res["undetermined"]}', (0, 220, 255)))
    elif v == 'PASS':
        lines.append(('DETECTOR: PASS - explained', (80, 255, 80)))
    if res['layers']:
        lines.append((f' - explained as a floor layer (shadow/reflection): {sum(int(L["px"].sum()) for L in res["layers"])} px', (170, 170, 170)))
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
                pair = Pair(inp, world, k)
                res = check(pair, m[0], m[1])
                truth = (d['seg_id'][k] == tg) & (d['seg_type'][k] == 5)
                cover = (m[1] & truth).sum() / max(1, truth.sum())
                extra = (m[1] & ~truth).sum() / max(1, m[1].sum())
                kinds = ';'.join(f'{f["kind"].split(":")[0]}/{int(f["px"].sum())}/{f["gain"]:.0f}' for f in res['findings'])
                wh = '' if res['whole'] is None else f'{res["whole"]:.0f}'
                print(f'{world}\t{k}\t{which}\t{verdict(res)}\t{cover:.2f}\t{extra:.2f}\t{wh}\t{kinds}', flush=True)
        return
    want = {}
    for a in sys.argv[1:]:
        w_, k = a.split(':')
        want.setdefault(w_, []).append(int(k))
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
                summ = '; '.join(f'{f["kind"]} {f["side"]} {f["segs"]}seg {int(f["px"].sum())}px net{f["gain"]:.0f}' for f in res['findings'])
                print(f'{world} {k} {name:7s}: {verdict(res)} | A {pair.A:.0f} eps {pair.mismatch:.3f} spread {res.get("spread", 0):.2f} told {res.get("told", 0):.0f} layers {len(res["layers"])} whole {res["whole"] if res["whole"] is None else round(res["whole"])} | {summ}', flush=True)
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
