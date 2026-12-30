"""t70/t70lib.py: T70 helpers (design 055 §120), used by hold70.py.
- crm(): CRM many-lag cover / reveal against the boundary's OWN static parallax (replaces the T69 CRV far-band test).
  Static model of the crop around the object at g vs g - dirn L (L = 2 / 4 / 8): camera rotation + epipolar parallax q(rho) = K (R K^-1 p + rho t)
  (pose 'e', as bg66), with ONE inverse depth for the object zone (rho_in, fitted jointly over all lags on the object's textured px, its edges
  included) and one for the surroundings (rho_out, textured px of the ring). A static depth edge is explained at every lag by
  {rho_in, rho_out} (+-DRB band, +-1 px pose tolerance): the cover / reveal it shows is the parallax its own depths predict. Band px
  (dilate 4 / erode 2 around the outline) that NO static depth explains are own-motion px. Noise tau per lag from the ring's own residual.
  'moving' if at the longest lag >= MINS px and a rate >= UM, > 3 x the ring's unexplained rate + 0.05, and the rate grows with lag
  (u8 >= GRW u2, u4 >= u2) or is unexplained at every lag (band saturated by a faster mover); 'static' if the rate stays <= ring rate + 0.05 at every lag; else 'unknown'.
- merge_split(): MRG one-object rule (motion part) on an output mask: tex69 regions touching the mask that move (bg66 per-px test, both
  sides, MOV >= MRM, BG <= MRB) and keep touching for >= MRN consecutive frames are merged; regions inside the mask that are static
  (BG >= MSB, MOV < MSM) while another region of the mask moves are split off. Static regions are never merged.
"""
import time
import numpy as np, cv2
import sys
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t66')
import common61b as C, bg66 as BG
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t69'); import tex69 as TX
H, W = C.H, C.W
TRC = []
CP = dict(LAGS=(2, 4, 8), NRHO=9, RHOMAX=4.0, DRB=0.35, DR0=0.25, TAU0=6.0, TK=2.5, TH2=1.6, TEXR=3.0, MINS=8, UM=0.12, GRW=1.2, BIN=2, BOUT=4)
ST = dict(crm_calls=0, crm_mov=0, crm_static=0, crm_t=0.0, mrg_calls=0, mrg_add=0, mrg_px=0, spl_rem=0, spl_px=0, mrg_t=0.0)
K3 = np.ones((3, 3), np.uint8)
def _k(r): return np.ones((2 * r + 1, 2 * r + 1), np.uint8)
def _dil(m, r): return cv2.dilate(m.astype(np.uint8), _k(r)) > 0
def _ero(m, r): return cv2.erode(m.astype(np.uint8), _k(r)) > 0


def crm(clip, g, m, dirn, excl=None):
    t0 = time.time(); ST['crm_calls'] += 1
    a = int(m.sum())
    if a < 12: return 'unknown', 'small'
    ys, xs = np.nonzero(m); d = 2 * np.sqrt(a / np.pi); Rg = max(16, int(0.6 * d))
    y0, y1, x0, x1 = max(ys.min() - Rg, 0), min(ys.max() + Rg + 1, H), max(xs.min() - Rg, 0), min(xs.max() + Rg + 1, W)
    hh, ww = y1 - y0, x1 - x0; mr = m[y0:y1, x0:x1]; exr = np.zeros_like(mr) if excl is None else excl[y0:y1, x0:x1] & ~mr
    Lg = BG.blab(clip, g)[y0:y1, x0:x1]; gr = Lg[..., 0]
    gm = np.hypot(cv2.Sobel(gr, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gr, cv2.CV_32F, 0, 1, ksize=3)) / 8
    tex = gm >= CP['TEXR']
    band = (_dil(mr, CP['BOUT']) & ~_ero(mr, CP['BIN'])) & ~exr
    ring = _dil(mr, 14) & ~_dil(mr, 6) & ~exr
    zin = mr & tex; zout = (_dil(mr, 14) & ~mr & ~exr) & tex
    if zin.sum() < 6 or zout.sum() < 15: ST['crm_t'] += time.time() - t0; return 'unknown', 'no texture'
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64); P = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    K = C.M.KH; Ki = np.linalg.inv(K); geo = {}
    for L in CP['LAGS']:
        h = g - dirn * L
        if 0 <= h < clip.n:
            Rr, t = clip.rel(g, h); geo[L] = (h, K @ Rr @ Ki @ P, (K @ t)[:, None])
    if len(geo) < 2: ST['crm_t'] += time.time() - t0; return 'unknown', 'no lags'
    def warp(L, rho, dx=0, dy=0):
        h, A, b = geo[L]; q = A + np.asarray(rho).ravel()[None] * b if np.ndim(rho) else A + rho * b
        qx = (q[0] / q[2]).reshape(hh, ww).astype(np.float32) + dx; qy = (q[1] / q[2]).reshape(hh, ww).astype(np.float32) + dy
        inb = (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
        return np.sqrt(((cv2.remap(BG.blab(clip, h), qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - Lg) ** 2).sum(-1)), inb
    rhos = np.linspace(0, CP['RHOMAX'], CP['NRHO'])
    # one inverse depth per zone, jointly over all lags (static: one depth explains every lag); residual with +-1 px tolerance
    cin = np.zeros(len(rhos)); cout = np.zeros(len(rhos))
    for i, rho in enumerate(rhos):
        for L in geo:
            Dm = None
            for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                D_, _ = warp(L, rho, dx, dy); Dm = D_ if Dm is None else np.minimum(Dm, D_)
            cin[i] += float(np.median(Dm[zin])); cout[i] += float(np.median(Dm[zout]))
    rin, rout = float(rhos[np.argmin(cin)]), float(rhos[np.argmin(cout)])
    res = []
    for L in sorted(geo):
        Dm = np.full((hh, ww), np.inf, np.float32); ib = None
        for r0 in sorted({rin, rout}):
            db = max(CP['DRB'] * r0, CP['DR0'])
            for rho in (max(r0 - db, 0), r0, r0 + db):
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        D_, inb = warp(L, rho, dx, dy); Dm = np.minimum(Dm, D_)
                        if ib is None: ib = inb
        rv = Dm[ring & ib]
        tau = max(CP['TAU0'], CP['TK'] * float(np.median(rv))) if len(rv) >= 10 else np.inf
        bv = band & ib; U = bv & (Dm > CP['TH2'] * tau); uf = float((Dm[ring & ib] > CP['TH2'] * tau).mean()) if len(rv) else 0.0
        res.append((L, int(U.sum()), float(U.sum() / max(bv.sum(), 1)), uf))
    ST['crm_t'] += time.time() - t0
    (L2, n2, u2, f2), (L8, n8, u8, f8) = res[0], res[-1]; u4 = res[1][2] if len(res) > 2 else u2
    det = f"rho {rin:.2f}/{rout:.2f} " + ' '.join(f'L{L}:{n}/{u:.2f}/{f:.2f}' for L, n, u, f in res)
    grow = u8 >= CP['GRW'] * u2 and u4 >= u2                                   # cover / reveal strip grows with lag
    allu = all(n >= CP['MINS'] and u >= CP['UM'] and u > 3 * f + 0.05 for _, n, u, f in res)   # unexplained at every lag (saturated band)
    if n8 >= CP['MINS'] and u8 >= CP['UM'] and u8 > 3 * f8 + 0.05 and (grow or allu):
        ST['crm_mov'] += 1; return 'moving', det
    if all(u <= f + 0.05 for _, _, u, f in res): ST['crm_static'] += 1; return 'static', det
    return 'unknown', det


MP = dict(MRN=3, MRM=0.4, MRB=0.3, MRA=0.6, MRMIN=6, MSB=0.6, MSM=0.1, MSMIN=15, MSMV=0.3, LAG=4, NC=4, PAD=12)


def merge_split(clip, g, mo, v, excl, hist):
    """returns (new mask, info); hist = per-hold list of (frame, [moving candidate masks]) (updated in place)."""
    t0 = time.time(); ST['mrg_calls'] += 1
    a = int(mo.sum())
    if a < 20: return mo, None
    ys, xs = np.nonzero(mo); d = int(max(MP['PAD'], 0.5 * np.sqrt(a)))
    y0, y1, x0, x1 = max(0, ys.min() - d), min(H, ys.max() + d + 1), max(0, xs.min() - d), min(W, xs.max() + d + 1)
    S = TX.segment(np.ascontiguousarray(clip.img(g)[y0:y1, x0:x1]), TX.palette(clip)); lab = S['lab']; n = S['n']
    mr = mo[y0:y1, x0:x1]; md = cv2.dilate(mr.astype(np.uint8), K3) > 0
    ins = np.bincount(lab[mr], minlength=n); tot = np.bincount(lab.ravel(), minlength=n)
    exf = (excl if excl is not None else np.zeros((H, W), bool))
    nb = [(-1, g - MP['LAG']), (1, g + MP['LAG'])]; nb = [q for q in nb if 0 <= q[1] < clip.n]
    def full(rm): z = np.zeros((H, W), bool); z[y0:y1, x0:x1] = rm; return z
    def motion(rm):
        r = BG.check(clip, g, full(rm), v, excl=exf | (mo & ~full(rm)), nbforce=nb)
        if r.get('why') != 'ok': return None
        return r['nmov'] / max(rm.sum(), 1), r['nbg'] / max(rm.sum(), 1)
    out = mr.copy(); info = dict(add=[], rem=[])
    # ---- split: static regions inside the mask while another region of it moves
    inr = [i for i in range(n) if ins[i] >= MP['MSMIN'] and ins[i] >= 0.5 * tot[i]]
    if len(inr) >= 2:
        mv = {i: motion(lab == i) for i in inr}
        if any(q is not None and q[0] >= MP['MSMV'] for q in mv.values()):
            for i, q in mv.items():
                if q is not None and q[1] >= MP['MSB'] and q[0] < MP['MSM'] and (out & ~(lab == i)).sum() >= 0.3 * mr.sum():
                    out &= ~(lab == i); info['rem'].append(int(ins[i])); ST['spl_rem'] += 1; ST['spl_px'] += int(ins[i])
    # ---- merge: touching, bounded, moving, persistent
    touch = np.bincount(lab[md & ~mr], minlength=n)
    edge = np.zeros(n, bool); edge[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True
    cands = [i for i in np.argsort(-touch) if touch[i] >= 2 and ins[i] < 0.5 * tot[i] and MP['MRMIN'] <= tot[i] <= MP['MRA'] * a and not edge[i]][:MP['NC']]
    movc = []
    prev = hist[-1] if hist and hist[-1][0] == g - 1 or (hist and hist[-1][0] == g + 1) else None
    for i in cands:
        rm = lab == i; q = motion(rm)
        if q is None or q[0] < MP['MRM'] or q[1] > MP['MRB']: continue
        fm = full(rm); run = 1
        if prev is not None:
            for pm, pr in prev[1]:
                if (cv2.dilate(pm.astype(np.uint8), _k(2)) > 0)[fm].mean() >= 0.3: run = pr + 1; break
        movc.append((fm, run))
        if run >= MP['MRN']: out |= rm; info['add'].append(int(rm.sum())); ST['mrg_add'] += 1; ST['mrg_px'] += int(rm.sum())
    hist.append((g, movc));
    if len(hist) > 4: hist.pop(0)
    res = mo.copy(); res[y0:y1, x0:x1] = out
    ST['mrg_t'] += time.time() - t0
    return res, info
