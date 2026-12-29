"""t45b/test45b.py: the three look tests on one consecutive frame list (used by sim45b.py and births45b_run.py).
frs = consecutive frames [dict(k, t, rgb full RGB, R cam->world (any consistent chain), C, nr (floor normal in cam coords, to the floor),
h (camera height), fl (nr, h) or None, cells (ToF) or None, gap)], masks = {k: half-res bool lock mask}.
  new45b(frs, j0, zone, ...) : T45b test (win45b.new_test) on frs[j0:] for windows 0.5 / 1.0 s -> {G5: {look, tile, comb}, G10: ...}
  e4(frs, j1, masks, zone)    : fixate42 replica, frames j1-3..j1 (3 verdicts, first fixation frame None as online) -> decision
  r4(frs, j0, j1, masks, zone): rel43b (REL_SET) per frame on j0..j1 (buffer from frs[0]), first frame None, <= 4 frames -> decide
foot_depth(zone, R or nr, h): floor depth at the zone's lowest point (None at the image bottom) - the depth used for the split."""
import sys, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in ('t45b', 't43b', 't43'): sys.path.insert(0, f'{N}/{p}')
import win45b, e4_45b as E4, rel43b as RL
RPS = dict(RL.RP); RPS.update(RL.REL_SET)


def unpack(m, H2=320, W2=180): return np.unpackbits(m)[:H2 * W2].reshape(H2, W2).astype(bool)


def foot_depth(K, zone, nr, h):
    ys, xs = np.nonzero(zone)
    if len(xs) == 0 or ys.max() >= zone.shape[0] - 2: return None
    d = np.array([(2.0 * xs.mean() - K[0, 2]) / K[0, 0], (2.0 * ys.max() - K[1, 2]) / K[1, 1], 1.0]); nd = float(d @ nr)
    if nd <= 1e-3: return None
    z = h / nd
    return z if z < 8.0 else None


def new45b(frs, j0, zone, K, PP, PS):
    out = {}
    for W in (0.5, 1.0):
        r = win45b.new_test(frs[j0:], K, PP, PS, zone, W); out[f'G{int(W * 10)}'] = r
    return out


def e4(frs, j1, masks, zone, K):
    if j1 - 3 < 0: return 'none'
    fr = []
    for f in frs[j1 - 3:j1 + 1]:
        if f.get('gap') and fr: return 'none'
        fr.append(dict(rgb=f['rgb'], R=f['R'], C=f['C'], nr=f['nr'], h=f['h'], mask=masks.get(f['k'], zone)))
    d, vs = E4.e4_window(fr, K)
    return E4.decide([None] + vs)


def r4(frs, j0, j1, masks, zone, K):
    E = RL.RelMotion(K); vs = []
    for n, f in enumerate(frs[:j1 + 1]):
        gap = n == 0 or f.get('gap')
        rel = None if gap else f['R'].T @ frs[n - 1]['R']; stp = None if gap else f['R'].T @ (frs[n - 1]['C'] - f['C'])
        E.push(f['rgb'], f['t'], gap, rel, stp)
        if n == j0: vs.append(None)
        elif j0 < n <= j1 and len(vs) < 4:
            m = masks.get(f['k'], zone); ys, xs = np.nonzero(m)
            fd = None
            if len(xs) and 2 * ys.max() < 638: fd = E.foot_depth(2.0 * xs.mean(), 2.0 * ys.max(), f['nr'], f['h'])
            zmin = max(0.25, 0.7 * fd) if fd is not None else 0.5
            vr, _ = RL.verdict_rel(E.evidence_rel(m, zmin, RPS), fd, RPS); vs.append(vr)
        E.commit()
    return E4.decide(vs) if len(vs) >= 2 else 'none'
