"""Moving edges along each piece's outline, straight or curved (user, 2026-11-10): an edge is a run of outline
points at least 8 px long whose motions agree with one velocity. Each outline point gives one constraint:
its motion along its own normal (the aperture problem hides the rest). A straight edge fixes one direction; a
curved one, whose normals turn, may fix both. An edge moves if no still shift (the parallax segment of
still_set) explains its points. Then, one by one, the piece's velocity from its moving edges, with the
conflicts recorded. Analysis only; truth only labels the printout.

  python debug/design_039/edge_vel2.py file.npz frame [min_area] [drawing.png]   (ALL=1: every piece)
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import edge_regions as ER  # noqa: E402
import motion_evidence as ME  # noqa: E402

R_IN, R_OUT = 6, 2  # profile: inside the piece to just beyond its outline
U, STEP = 16.0, 0.25  # normal shifts searched
POOL = 2  # outline points pooled each side (the blur's width) for one point's cost curve
EDGE_TAIL = 7.32 / 3.29  # edge_calib.py on the tuning worlds (seq037F11, every 10th frame): 99.9 % quantile / normal's
SUPPORT = 3 + POOL  # outline points each side a point's measurement leans on (smoothing + pooling)
MIN_EDGE = 8  # px (user)
ZERO_MEAN = os.environ.get("ZM", "1") == "1"
CHI = lambda k: ME.chi2_level(ME.ALPHA, max(int(round(k)), 1))  # noqa: E731
EFF = lambda n_pts: max(n_pts / (2 * POOL + 1), 1.0)  # independent points among pooled neighbours  # noqa: E731


def bil(img, xs, ys):
    xs, ys = np.asarray(xs, np.float32).ravel(), np.asarray(ys, np.float32).ravel()
    out = [cv2.remap(img, xs[None, i : i + 30000], ys[None, i : i + 30000], cv2.INTER_LINEAR)[0] for i in range(0, len(xs), 30000)]
    return np.concatenate(out) if out else np.zeros((0,) + img.shape[2:], np.float32)


def outline(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        p = c[:, 0, :].astype(float)
        if len(p) < MIN_EDGE * 2:
            continue
        sm = np.stack([np.convolve(np.r_[p[-3:, k], p[:, k], p[:3, k]], np.ones(7) / 7, "valid") for k in range(2)], 1)
        tang = np.roll(sm, -2, 0) - np.roll(sm, 2, 0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([tang[:, 1], -tang[:, 0]], 1)
        probe = np.round(sm + 2.5 * nrm).astype(int)
        h, w = mask.shape
        inside = mask[np.clip(probe[:, 1], 0, h - 1), np.clip(probe[:, 0], 0, w - 1)] > 0
        nrm[inside] *= -1  # outward
        out.append((sm, nrm))
    return out


def straight_enough(nr):
    """A point's 1-D profile reads one edge crossed at right angles over its whole support (the 7-point
    smoothing of the outline and the pooled neighbours, SUPPORT points each side). Near a corner the smoothed
    normal is an average of two faces' normals and the profile reads both: left out. Straight enough: the
    normal turns over the support by less than the angle that moves the profile's far end (R_IN inside) by one
    pixel."""
    ang = np.unwrap(np.arctan2(nr[:, 1], nr[:, 0]))
    n = len(ang)
    k = SUPPORT
    ext = np.r_[ang[-k:] - (ang[-1] - ang[0] + (ang[1] - ang[0])) * 0, ang, ang[:k]]
    turn = np.array([np.ptp(np.unwrap(np.r_[ang, ang][i - k + n : i + k + 1 + n] if True else ext)) for i in range(n)])
    return turn <= 1.0 / R_IN


def point_costs(pts, nrm, now, then, valid, unit):
    """Each outline point's cost curve over normal shifts (pooled with its neighbours), its best shift and
    that shift's standard deviation (Laplace, the noise or the misfit at the best shift if larger)."""
    n_pt = len(pts)
    offs = np.arange(-R_IN, R_OUT + 1, 1.0)
    P = pts[:, None, :] + offs[None, :, None] * nrm[:, None, :]
    pn = bil(now, P[..., 0], P[..., 1]).reshape(n_pt, len(offs), 3)
    if ZERO_MEAN:
        # each profile less its own mean: a light brightening or dimming the whole stretch (pulsing_light_*)
        # changes no shape; a step stays a step, a flat stretch says nothing
        pn = pn - pn.mean(1, keepdims=True)
    us = np.arange(-U, U + STEP / 2, STEP)
    C = np.zeros((n_pt, len(us)))
    for j, u in enumerate(us):
        qx, qy = P[..., 0] - u * nrm[:, None, 0], P[..., 1] - u * nrm[:, None, 1]
        pt = bil(then, qx, qy).reshape(n_pt, len(offs), 3)
        if ZERO_MEAN:
            pt = pt - pt.mean(1, keepdims=True)
        ok = bil(valid.astype(np.float32), qx, qy).reshape(n_pt, len(offs)) > 0.5
        r = np.where(ok, ((pn - pt) ** 2).sum(-1), np.nan)
        C[:, j] = np.nanmean(r, 1) * len(offs)
    # pool neighbours along the outline (cyclic)
    k = np.ones(2 * POOL + 1)
    Cp = np.stack([np.convolve(np.r_[C[-POOL:, j], C[:, j], C[:POOL, j]], k, "valid") for j in range(len(us))], 1)
    npx = len(offs) * (2 * POOL + 1)
    best = np.nanargmin(np.nan_to_num(Cp, nan=np.inf), 1)
    u0 = us[best].copy()
    var = np.full(n_pt, np.inf)
    for i in range(n_pt):
        b = best[i]
        if 0 < b < len(us) - 1 and np.isfinite(Cp[i, b - 1 : b + 2]).all():
            c2 = (Cp[i, b - 1] - 2 * Cp[i, b] + Cp[i, b + 1]) / STEP**2
            if c2 > 0:
                u0[i] += 0.5 * (Cp[i, b - 1] - Cp[i, b + 1]) / (Cp[i, b - 1] - 2 * Cp[i, b] + Cp[i, b + 1]) * STEP
                sig2 = max(unit * ((1 - 1 / len(offs)) if ZERO_MEAN else 1.0), Cp[i, b] / npx / 3.0)
                var[i] = 2 * sig2 * ME.CORR_LEN / c2
        # a second dip as good elsewhere: the match is not unique, the point says nothing
        far = np.abs(us - us[b]) > 2.0
        if np.isfinite(Cp[i, far]).any() and np.nanmin(Cp[i, far]) < Cp[i, b] + 2 * max(unit, 1e-6) * CHI(1) * (2 * POOL + 1):
            var[i] = np.inf
    return u0, var


def fit(nr, u, var):
    """Velocity from normal constraints, its information matrix, and the chi-squared misfit. Neighbouring
    points share their pooled stretches: 2 * POOL + 1 of them carry one point's worth of evidence."""
    w = np.where(np.isfinite(var), 1.0 / np.maximum(var, 1e-12), 0.0) / (2 * POOL + 1)
    A = (nr * w[:, None]).T @ nr
    b = (nr * w[:, None]).T @ u
    v = np.linalg.pinv(A, rcond=1e-6) @ b
    return v, A, float((w * (nr @ v - u) ** 2).sum())


def edges(u, var, nr):
    """Runs of outline points that one velocity explains (cyclic outline). Greedy: grow from the most certain
    point while the run's misfit stays within chance. A single point that disagrees (a false match: 1-3 % of
    still floor points, calibrated) is left out and recorded; as many in a row as one pooled stretch
    (2 * POOL + 1) end the edge, as does a point that measured nothing (a corner, a flat stretch)."""
    n = len(u)
    used = np.zeros(n, bool)
    out_pts = np.zeros(n, bool)
    order = np.argsort(np.where(np.isfinite(var), var, np.inf))
    runs = []
    for s in order:
        if used[s] or not np.isfinite(var[s]):
            continue
        members = [s]
        lo = hi = s
        for direction in (1, -1):
            misses = []
            while True:
                nxt = (hi + 1) % n if direction > 0 else (lo - 1) % n
                if used[nxt] or not np.isfinite(var[nxt]) or nxt in members or nxt in misses or len(members) + len(misses) >= n:
                    break
                trial = np.array(members + [nxt])
                if len(trial) >= 2:
                    _, _, chi = fit(nr[trial], u[trial], var[trial])
                    if chi > CHI(EFF(len(trial)) - 2 if EFF(len(trial)) > 3 else 1):
                        misses.append(nxt)
                        if len(misses) >= 2 * POOL + 1 and all(((m_ - misses[0]) * direction) % n < 2 * POOL + 1 for m_ in misses[-(2 * POOL + 1):]):
                            break
                        if direction > 0:
                            hi = nxt
                        else:
                            lo = nxt
                        continue
                members.append(nxt)
                for m_ in misses:
                    out_pts[m_] = True
                misses = []
                if direction > 0:
                    hi = nxt
                else:
                    lo = nxt
            # trailing misses (the run ended there) are not part of it
            if direction > 0:
                hi = members[-1]
                fwd = len(members)
            else:
                lo = members[-1] if len(members) > fwd else s
        idx = np.arange(lo, lo + (hi - lo) % n + 1) % n
        used[idx] = True
        mem = np.array(sorted(set(members), key=lambda m_: (m_ - lo) % n))
        if len(idx) >= MIN_EDGE:
            runs.append((idx, mem))
    return runs, out_pts


def main():
    path, f = sys.argv[1], int(sys.argv[2])
    min_area = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    out_png = sys.argv[4] if len(sys.argv) > 4 else None
    z = np.load(path)
    K = z["K"]
    R, t = z["flow_R"][f], z["flow_t"][f]
    nrm_g, hh = z["sensor_normal"][f - 1], float(z["sensor_height"][f - 1])
    H = K @ (R + np.outer(t, nrm_g) / hh) @ np.linalg.inv(K)
    now, then = z["noisy"][f], z["noisy"][f - 1]
    cache = {}
    sn, st, valid, _ = ER._frames(H, now, then, cache)
    unit = cache["unit"]
    lab = ER.partition(now, ER.noise_edges(sn), ER.MIN_TEST)
    tg = z["target_alone"][f].astype(bool)
    cam = (K, (R, t, z["flow_cov"][f], (nrm_g, hh)))
    draw = cv2.cvtColor(now, cv2.COLOR_RGB2BGR).copy()
    h, w = lab.shape
    for q in np.unique(lab):
        m = lab == q
        if q <= 0 or m.sum() < min_area or (tg[m].mean() < 0.3 and not os.environ.get("ALL")):
            continue
        ys, xs = np.nonzero(m)
        sset = ER.still_set(cam, H, float(xs.mean()), float(ys.mean()), steps=24)
        still_pts = sset[0] if sset is not None else np.zeros((1, 2))
        print(f"piece {q}: {m.sum()} px, target share {tg[m].mean():.2f}")
        moving = []
        for pts, nr in outline(m):
            keep = (pts[:, 0] > U + R_IN + 2) & (pts[:, 0] < w - U - R_IN - 3) & (pts[:, 1] > U + R_IN + 2) & (pts[:, 1] < h - U - R_IN - 3)
            keep &= straight_enough(nr)
            u, var = point_costs(pts, nr, sn, st, valid, unit)
            var[~keep] = np.inf
            runs, outs = edges(u, var, nr)
            for idx, mem in runs:
                n_out = int(outs[idx].sum())
                idx_all = idx
                idx = mem
                ok = np.isfinite(var[idx])
                v, A, chi = fit(nr[idx][ok], u[idx][ok], var[idx][ok])
                ev, evec = np.linalg.eigh(A)
                sd = 1.0 / np.sqrt(np.maximum(ev, 1e-12))
                # moving: no still shift explains its points
                chi_still = min(fit_cost(nr[idx][ok], u[idx][ok], var[idx][ok], s) for s in densify(still_pts))
                dof = int(ok.sum())
                # beyond what its own best velocity leaves, at chance ALPHA. The edge-level spread on still floor edges
                # is heavier-tailed than the noise model says (edge_calib: 99.9 % of still edges within
                # |z| 7.3, not 3.29): the 1-dof gap is widened by that calibrated factor.
                mv = chi_still - chi > CHI(1) * EDGE_TAIL**2
                curv = np.degrees(np.ptp(np.unwrap(np.arctan2(nr[idx][:, 1], nr[idx][:, 0]))))
                c = pts[idx].mean(0)
                print(f"   edge at ({c[0]:.0f},{c[1]:.0f}) {len(idx_all)} px ({n_out} left out), normals turn {curv:.0f} deg, informative {dof}: v {np.round(v, 2)} sd {np.round(sd, 2)} along {np.round(evec.T, 2).tolist()} | misfit {chi:.1f} (chance {CHI(EFF(dof) - 2 if EFF(dof) > 3 else 1):.1f}) still {chi_still:.1f} -> {'MOVING' if mv else 'still/unsure'}")
                col = (0, 0, 255) if mv else (0, 200, 0)
                for p in pts[idx_all]:
                    draw[int(round(p[1])), int(round(p[0]))] = col
                if mv:
                    moving.append((nr[idx][ok], u[idx][ok], var[idx][ok], c, chi_still - chi))
        # one by one: the most certain moving edge, then the others; conflicts recorded
        if not moving:
            print("   no moving edge")
            continue
        # the user's order: the edge whose motion is surest first (its evidence against every still shift)
        moving.sort(key=lambda e: -e[4])
        NR, UU, VV = moving[0][0], moving[0][1], moving[0][2]
        for e in moving[1:]:
            v_now, A_now, _ = fit(NR, UU, VV)
            _, _, chi_e = fit_cost_full(e[0], e[1], e[2], v_now, A_now)
            if chi_e > CHI(EFF(len(e[1]))) * EDGE_TAIL**2:
                print(f"   CONFLICT edge at ({e[3][0]:.0f},{e[3][1]:.0f}): misfit {chi_e:.1f} against the velocity so far {np.round(v_now, 2)}")
                continue
            NR, UU, VV = np.r_[NR, e[0]], np.r_[UU, e[1]], np.r_[VV, e[2]]
        v, A, chi = fit(NR, UU, VV)
        ev = np.linalg.eigvalsh(A)
        print(f"   piece velocity {np.round(v, 2)} (sd {np.round(1 / np.sqrt(np.maximum(ev, 1e-12)), 2)})")
        c = np.array([xs.mean(), ys.mean()])
        cv2.arrowedLine(draw, tuple(np.round(c).astype(int)), tuple(np.round(c + 3 * v).astype(int)), (255, 255, 0), 1, tipLength=0.2)
    if out_png:
        cv2.imwrite(out_png, cv2.resize(draw, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


def densify(pts):
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        m = max(1, int(np.ceil(np.hypot(*(b - a)) / 0.25)))
        out += [(1 - s) * a + s * b for s in np.arange(1, m + 1) / m]
    return out


def fit_cost(nr, u, var, v):
    w = np.where(np.isfinite(var), 1.0 / np.maximum(var, 1e-12), 0.0) / (2 * POOL + 1)
    return float((w * (nr @ v - u) ** 2).sum())


def fit_cost_full(nr, u, var, v, A_prior):
    """An edge's misfit against a velocity known with information A_prior (its uncertainty widens the test)."""
    cov_v = np.linalg.inv(A_prior + 1e-8 * np.eye(2))  # a direction nothing fixed yet: unknown, not zero
    pred_var = np.einsum("ij,jk,ik->i", nr, cov_v, nr)
    var2 = var + pred_var
    return None, None, fit_cost(nr, u, var2, v)


if __name__ == "__main__":
    main()
