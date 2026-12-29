"""Two-sided smoother (034): later frames help label earlier ones. OFFLINE labelling (a teacher), not run-time:
the run-time rule 'only past frames' does not apply here. Truth: calibration of the transitions and scoring only
(declared).

Per pixel x of frame k, the judge's evidence for 'object' from frame k ALONE (complete_v3.py --no-temporal
--save-lc): E(k, x) = log-likelihood ratio of the piece judged there (cat 2), or a measured constant for SAM 2's
never-judged core (cat 1) and for pixels never judged (cat 0); P(k, x) = that piece's prior log-odds.
The same surface point at k and k+1 is linked by RAFT flow (y = x + fwd_{k+1}(x)); a link holds with a probability
measured from truth per bin of its forward-backward inconsistency |fwd(x) + back(y)| (occlusion, flow errors), as
a 2x2 label transition. Messages carry EVIDENCE (likelihoods), not decisions (034: a decision passed on reinforced
its own misses):
    B(k, x) = log [a e^l + 1 - a] - log [b e^l + 1 - b],  l = E(k+1, y) + B(k+1, y),
    a = P(z_{k+1} = O | z_k = O, bin), b = P(z_{k+1} = O | z_k = N, bin)
F(k, x) the same from k-1 through the backward flow. Smoothed log-odds S = P + E + F + B (frame k's evidence and
prior once). Object where S > 0.

  python debug/design_034/smooth.py --calib            # transitions + constants from the 10 seed-300 runs
  python debug/design_034/smooth.py [world ...]        # smooth, score (eye level, 3 px), draw every wrong frame
  --piece: one label per unit of frame k (a judged piece, a connected part of SAM 2's never-judged core); the
           messages into it are averaged over its pixels (its pixels' links are samples of the SAME label link;
           034b: per-pixel labels let one pixel of a rejected piece flip alone)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from frame_size import HEIGHT as IMG_H, WIDTH as IMG_W  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'debug/design_033'))
sys.argv, _argv = sys.argv[:1], sys.argv  # complete_v3 reads flags from argv at import
import complete_v3 as C  # noqa: E402
import render_problems as RP  # noqa: E402
sys.argv = _argv

WORLDS = ['pulsing_light_wood', 'walker_on_wood', 'wood_fast', 'carpet_rolling', 'pulsing_light_circle', 'stop_and_go',
          'wood_circle', 'tile_approach', 'plain_crossing', 'tile_fast']
BINS = (0.5, 1.0, 2.0, 4.0)  # px of forward-backward inconsistency; above the last: one bin
TAB = ROOT / 'debug/design_034/smooth_tables.json'
OUTD = ROOT / ('samples/design_034/smooth_spatial2_problem_frames' if '--spatial' in sys.argv else 'samples/design_034/smooth_piece_problem_frames' if '--piece' in sys.argv else 'samples/design_034/smooth_problem_frames')
V, U = np.mgrid[0:IMG_H, 0:IMG_W]
PIECE = '--piece' in sys.argv  # one label per unit (judged piece / connected part of SAM 2's core): messages averaged


def units(cat, lr, pr):
    """Units of frame k: 4-connected pixels with the same (cat, lr, pr): a judged piece stores one lr / pr on all its
    pixels (two touching pieces with identical float16 values for both are not expected; then they merge). -1 outside
    SAM 2's mask where nothing was judged (cat 0: per pixel)."""
    import cv2
    key = (cat.astype(np.int64) << 32) | (lr.view(np.uint16).astype(np.int64) << 16) | pr.view(np.uint16).astype(np.int64)
    on = cat > 0
    out = np.full(cat.shape, -1, np.int64)
    if not on.any():
        return out
    u, inv = np.unique(key[on], return_inverse=True)
    kid = np.full(cat.shape, -1, np.int64)
    kid[on] = inv
    nxt = 0
    for i in range(len(u)):
        m = (kid == i).astype(np.uint8)
        n, lab = cv2.connectedComponents(m, connectivity=4)
        sel = lab > 0
        out[sel] = lab[sel] - 1 + nxt
        nxt += n - 1
    return out


def unit_mean(M, lab):
    if lab is None:
        return M
    on = lab >= 0
    s = np.bincount(lab[on], M[on].astype(np.float64))
    n = np.bincount(lab[on])
    out = M.copy()
    out[on] = (s / np.maximum(n, 1))[lab[on]]
    return out


def load(world):
    # each array read ONCE (an npz decompresses the whole array on every access)
    d_ = np.load(ROOT / f'data/seq029/{world}_s{C.V1.SEEDS[world]}.npz')
    tg = int(d_['target_geom'])
    d = {'truth': (d_['seg_id'] == tg) & (d_['seg_type'] == 5), 'noisy': d_['noisy']}
    z_ = np.load(ROOT / f'debug/design_033/lc_{world}.npz')
    z = {k: z_[k] for k in z_.files}
    rf_ = np.load(ROOT / f'data/seq029/raft_{world}.npz')
    rf = {'back': rf_['back'], 'fwd': rf_['fwd']}
    return d, z, rf, tg


def truth(d, tg, k):
    return d['truth'][k]


def link(flow_a, flow_b):
    """Pixel x of frame A -> y = x + flow_a(x) in frame B; inconsistency |flow_a(x) + flow_b(y)| (flow_b: B -> A)."""
    fa = flow_a.astype(np.float32)
    yx = np.rint(U + fa[0]).astype(np.int64)
    yy = np.rint(V + fa[1]).astype(np.int64)
    ok = (yx >= 0) & (yx < IMG_W) & (yy >= 0) & (yy < IMG_H) & np.isfinite(fa[0]) & np.isfinite(fa[1])
    yx, yy = np.where(ok, yx, 0), np.where(ok, yy, 0)
    fb = flow_b.astype(np.float32)
    inc = np.hypot(fa[0] + fb[0][yy, yx], fa[1] + fb[1][yy, yx])
    b = np.searchsorted(np.array(BINS), inc, side='right')
    return yy, yx, ok, b


def calibrate():
    n = {'bwd': np.zeros((len(BINS) + 1, 2, 2)), 'fwd': np.zeros((len(BINS) + 1, 2, 2))}
    cat_n = np.zeros((2, 2))  # cat 0 / 1 x truth
    for w in WORLDS:
        d, z, rf, tg = load(w)
        cat, done = z['cat'], set(z['done'].tolist())
        T = {k: truth(d, tg, k) for k in done}
        for k in done:
            for c in (0, 1):
                m = cat[k] == c
                cat_n[c, 1] += float((T[k] & m).sum())
                cat_n[c, 0] += float((~T[k] & m).sum())
            reg = cat[k] > 0
            # backward message direction: k -> k+1 by fwd[k+1]; forward: k -> k-1 by back[k]
            for key, k2, fa, fb in (('bwd', k + 1, 'fwd', 'back'), ('fwd', k - 1, 'back', 'fwd')):
                if k2 not in done:
                    continue
                kk = k + 1 if key == 'bwd' else k  # flow arrays are indexed by the later frame
                yy, yx, ok, b = link(rf[fa][kk], rf[fb][kk])
                sel = reg & ok
                z1 = T[k][sel].astype(int)
                z2 = T[k2][yy[sel], yx[sel]].astype(int)
                np.add.at(n[key], (b[sel], z1, z2), 1)
        print(f'{w}: done', flush=True)
    tab = {}
    for key in n:
        rows = []
        for bi in range(len(BINS) + 1):
            c = n[key][bi]
            a = (c[1, 1] + 0.5) / (c[1].sum() + 1)
            b = (c[0, 1] + 0.5) / (c[0].sum() + 1)
            rows.append([float(a), float(b)])
            print(f'{key} bin {bi} (inconsistency < {BINS[bi] if bi < len(BINS) else "inf"} px): from object {int(c[1].sum())} stay {a:.4f}; from not {int(c[0].sum())} -> object {b:.5f}')
        tab[key] = rows
    for c in (0, 1):
        p = (cat_n[c, 1] + 0.5) / (cat_n[c].sum() + 1)
        tab[f'cat{c}'] = float(math.log(p / (1 - p)))
        print(f'cat {c}: pixels {int(cat_n[c].sum())}, object share {p:.6f}, log-odds {tab[f"cat{c}"]:+.2f}')
    TAB.parent.mkdir(parents=True, exist_ok=True)
    TAB.write_text(json.dumps(tab, indent=1))
    print('written', TAB)


def message(lam, a, b):
    return np.logaddexp(np.log(a) + lam, np.log1p(-a)) - np.logaddexp(np.log(b) + lam, np.log1p(-b))


def smooth(world, tab):
    d, z, rf, tg = load(world)
    cat, done = z['cat'], set(z['done'].tolist())
    nf = cat.shape[0]
    E = np.zeros((nf, IMG_H, IMG_W), np.float32)
    P = np.zeros((nf, IMG_H, IMG_W), np.float32)
    LAB = {}
    for k in done:
        if PIECE:
            LAB[k] = units(cat[k], z['lr'][k], z['pr'][k])
        E[k] = np.where(cat[k] == 2, z['lr'][k].astype(np.float32), np.where(cat[k] == 1, tab['cat1'], tab['cat0']))
        P[k] = np.where(cat[k] == 2, z['pr'][k].astype(np.float32), 0)
    # frames without a judgement (SAM 2 lost the target) carry no evidence; messages pass through them
    F = np.zeros_like(E)
    for k in range(2, nf):
        yy, yx, ok, b = link(rf['back'][k], rf['fwd'][k])
        lam = (E[k - 1] + F[k - 1])[yy, yx]
        a = np.array(tab['fwd'])[b, 0]
        bb = np.array(tab['fwd'])[b, 1]
        F[k] = unit_mean(np.where(ok, message(lam, a, bb), 0).astype(np.float32), LAB.get(k))
    B = np.zeros((IMG_H, IMG_W), np.float32)
    res = {}
    for k in range(nf - 1, 0, -1):
        if k < nf - 1:
            yy, yx, ok, b = link(rf['fwd'][k + 1], rf['back'][k + 1])
            lam = (E[k + 1] + Bn)[yy, yx]
            a = np.array(tab['bwd'])[b, 0]
            bb = np.array(tab['bwd'])[b, 1]
            B = unit_mean(np.where(ok, message(lam, a, bb), 0).astype(np.float32), LAB.get(k))
        Bn = B
        res[k] = (P[k] + E[k] + F[k] + B, P[k] + E[k] + F[k], P[k] + E[k])
    smooth.z = z
    return d, tg, done, res


# --- spatial coupling (034c) -----------------------------------------------------------------------------------------
# A pixel's label depends on its 4 neighbours' labels: logit P(z_i = O | rest) = a S_i + c + Js sum_{same unit} (2 z_j - 1)
# + Jd sum_{other unit} (2 z_j - 1). (a, c, Js, Jd) fitted by pseudo-likelihood on seed-300 truth (declared); at run
# time mean-field over the band around SAM 2's mask / the judged pieces. Fixes both extremes: an isolated pixel is pulled
# to its neighbours (per-pixel labels: 034b f20), a coherent part of a mixed piece keeps its own label (whole-unit
# labels: 034b f68).
SPATIAL = '--spatial' in sys.argv
SHIFTS4 = ((0, 1), (0, -1), (1, 0), (-1, 0))


def shift(a, dy, dx, fill):
    out = np.full_like(a, fill)
    H, W = a.shape
    out[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = a[max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


def nb_sums(v, lab):
    """v: +-1 (or 2q - 1) per pixel; sums over the 4 neighbours in the same unit / in another unit or none."""
    ss = np.zeros(v.shape, np.float64)
    sd = np.zeros(v.shape, np.float64)
    for dy, dx in SHIFTS4:
        vs = shift(v, dy, dx, 0.0)
        ls = shift(lab, dy, dx, -2)
        same = (ls == lab) & (lab >= 0)
        ss += np.where(same, vs, 0)
        sd += np.where(same, 0, vs)
    return ss, sd


def band(cat):
    import cv2
    return cv2.dilate((cat > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0


def spatial_decide(S, cat, lr, pr, sp, iters=30):
    a, c, Js, Jd = sp
    lab = units(cat, lr, pr)
    bd = band(cat)
    Sc = np.clip(S.astype(np.float64), -30, 30)
    # start from the two-sided per-pixel posterior (034d: a S + c alone is not a posterior: c offsets the neighbour
    # sums the fit saw, so a floor pixel with S = -5 started at object and the strong coupling locked a patch in)
    q = 1 / (1 + np.exp(-Sc))
    for _ in range(iters):
        ss, sd = nb_sums(2 * q - 1, lab)
        h = a * Sc + c + Js * ss + Jd * sd
        qn = 1 / (1 + np.exp(-np.clip(h, -50, 50)))
        q = np.where(bd, 0.5 * q + 0.5 * qn, q)
    return q > 0.5


def calibrate_spatial(tab):
    rng = np.random.default_rng(0)
    X, Y = [], []
    for w in WORLDS:
        d, tg, done, res = smooth(w, tab)
        z = smooth.z
        for k in sorted(res):
            if k not in done:
                continue
            t = truth(d, tg, k)
            lab = units(z['cat'][k], z['lr'][k], z['pr'][k])
            bd = band(z['cat'][k])
            ss, sd = nb_sums(np.where(t, 1.0, -1.0), lab)
            sel = bd & (rng.random(bd.shape) < 0.2)
            X.append(np.stack([np.clip(res[k][0][sel].astype(np.float64), -30, 30), np.ones(int(sel.sum())), ss[sel], sd[sel]], 1))
            Y.append(t[sel].astype(np.float64))
        print(f'{w}: done', flush=True)
    X, Y = np.concatenate(X), np.concatenate(Y)
    th = np.zeros(4)
    for it in range(50):  # Newton, logistic pseudo-likelihood
        p = 1 / (1 + np.exp(-np.clip(X @ th, -50, 50)))
        g = X.T @ (Y - p)
        Hm = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(4)
        step = np.linalg.solve(Hm, g)
        th += step
        if np.abs(step).max() < 1e-8:
            break
    print(f'pixels {len(Y)}, object share {Y.mean():.4f}; a {th[0]:.4f} c {th[1]:+.4f} Js {th[2]:.4f} Jd {th[3]:.4f}')
    tab['spatial'] = [float(x) for x in th]
    TAB.write_text(json.dumps(tab, indent=1))
    print('written', TAB)


def score(world, tab):
    d, tg, done, res = smooth(world, tab)
    names = ('two-sided', 'past only', 'frame only', 'two-sided + spatial')
    bad = [0, 0, 0, 0]
    z = smooth.z
    n = 0
    drawn = []
    for k in sorted(res):
        t = truth(d, tg, k)
        if t.sum() <= 50:
            continue
        n += 1
        for i in range(4 if SPATIAL else 3):
            m = spatial_decide(res[k][0], z['cat'][k], z['lr'][k], z['pr'][k], tab['spatial']) if i == 3 else res[k][i] > 0
            mi, fa = C.eye_errors(m, t)
            if mi.any() or fa.any():
                bad[i] += 1
                if i == (3 if SPATIAL else 0):
                    drawn.append(RP.render_frame(world, k, d['noisy'][k], t, m, f'smooth miss {int(mi.sum())} far {int(fa.sum())}', out_dir=OUTD))
    print(f'{world:22s} frames {n}: wrong ' + ', '.join(f'{names[i]} {bad[i]}' for i in range(4 if SPATIAL else 3)), flush=True)
    for p in drawn:
        print(f'   drawn: {p}', flush=True)
    return n, bad


if __name__ == '__main__':
    if '--calib-spatial' in sys.argv:
        calibrate_spatial(json.loads(TAB.read_text()))
    elif '--calib' in sys.argv:
        calibrate()
    else:
        tab = json.loads(TAB.read_text())
        ws = [a for a in sys.argv[1:] if not a.startswith('--')] or WORLDS
        tot = [0, 0, 0, 0, 0]
        for w in ws:
            n, bad = score(w, tab)
            tot[0] += n
            for i in range(len(bad)):
                tot[i + 1] += bad[i]
        print(f'all: frames {tot[0]}, wrong two-sided {tot[1]}, past only {tot[2]}, frame only {tot[3]}' + (f', two-sided + spatial {tot[4]}' if SPATIAL else ''))
