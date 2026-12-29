"""t29/tof29.py: design 055 T29 - ToF cells of a recorded twin run, recovered from the nav log's `tofz` (LOG_TOF=1), and ToF evidence
for an image blob.

tofz holds the ToF zones of each ToF frame in the gravity-levelled trunk frame (vnav tof.rs project_opt; robot frame, mm rounding),
split by class and in cell order: zf Floor, zh Hit (h > 0.02) / TooClose, zd NoFloor (expected floor point). The cell index is not
logged: each point is matched to the beam (tof.rs beams(), 8x8, 45 deg) whose ray passes through it (perpendicular residual), in
increasing cell order per class, with the class's height test (Floor: z <= 0.15*above; Hit: z > 0.02 or range < 0.1).

rec(tag) -> dict (cached in t29/cache/tof_TAG.npz):
  t (n,) row sim time; cls (n,64) int8: 0 none/empty, 1 floor, 2 hit, 3 nofloor; rng (n,64) range m (nofloor: range to the expected floor);
  P (n,64,3) world point (odom frame, z up; nofloor: the expected floor point); O (n,3) sensor origin (world); D (n,64,3) world beam dirs;
  res (n,64) match residual (m), amb (n,) points not matched.
Evidence: still_score(T, k, j) free-space consistency of cell (k, j) vs earlier ToF frames (0.18..0.6 s back) under the known head motion.
"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from cam import qmat
CACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29/cache'
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'
FOV = 45.0; NR = NC = 8


def beams():
    half = math.radians(FOV / 2 - FOV / NC / 2); step = 2 * half / (NC - 1)
    b = np.zeros((64, 3))
    for i in range(64):
        el = half - (i // NC) * step; az = half - (i % NC) * step
        b[i] = [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
    return b


B = beams()


def level_from_gravity(g):
    """tof.rs geom::level_from_gravity as a matrix (minimal rotation taking g to (0,0,-1))"""
    g = np.asarray(g, float); n = np.linalg.norm(g)
    if n < 0.5: return np.eye(3)
    g = g / n; ax = np.array([-g[1], g[0], 0.0]); s = np.linalg.norm(ax); c = -g[2]
    if s < 1e-9: return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    ax = ax / s; a = math.atan2(s, c)
    Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(a) * Kx + (1 - math.cos(a)) * Kx @ Kx


def _cost(pts, s, d, above, kind, used):
    """(m,64) cost of point -> beam (inf = impossible) and the range per pair"""
    if len(pts) == 0: return np.zeros((0, 64)), np.zeros((0, 64))
    q = np.asarray(pts, float) - s[:2]
    dh = d[:, :2]; nh = np.maximum(np.linalg.norm(dh, axis=1), 1e-9)
    r = (q @ dh.T) / nh ** 2
    perp = np.abs(q[:, 1:2] * dh[None, :, 0] - q[:, 0:1] * dh[None, :, 1]) / nh
    z = above + r * d[None, :, 2]
    ok = (r > 0) & (perp <= 0.006 + 0.01 * np.abs(r)) & ~used[None, :]
    if kind == 'f': ok &= (z <= 0.15 * above + 0.004) & (z >= -0.10); c = perp + 0.3 * np.abs(z)
    elif kind == 'd': ok &= (d[None, :, 2] < 0) & (np.abs(z) < 0.01); c = perp
    else: ok &= (z > 0.015) | (np.hypot(q[:, 0], q[:, 1])[:, None] < 0.12); c = perp
    return np.where(ok, c, np.inf), r


def _match(pts, s, d, above, kind, used):
    """monotonic assignment (points in cell order -> strictly increasing beams) of minimum total cost; unassignable points skipped.
    -> list of (beam or -1, cost, range)"""
    C, R = _cost(pts, s, d, above, kind, used); m = len(C)
    if m == 0: return []
    BIG = 1e3   # skipping a point costs BIG
    D = np.full((m + 1, 65), np.inf); D[0, :] = 0.0; arg = np.zeros((m + 1, 65), np.int16)
    # D[i, j] = best cost of the first i points using beams < j (j = 0..64)
    for i in range(1, m + 1):
        c = C[i - 1]
        take = np.full(65, np.inf); take[1:] = D[i - 1, :64] + c          # point i-1 -> beam j-1
        skip = D[i - 1] + BIG
        best = np.minimum(take, skip); src = np.where(take <= skip, 1, 0)
        # carry: D[i, j] = min over j' <= j of best[j'] (beams below j left unused)
        cm = np.minimum.accumulate(best); am = np.zeros(65, np.int64)
        for j in range(65): am[j] = j if (j == 0 or best[j] <= cm[j - 1]) else am[j - 1]
        D[i] = cm; arg[i] = np.where(src[am] == 1, am, -am - 1)
    out = [None] * m; j = 64
    for i in range(m, 0, -1):
        a = int(arg[i, j])
        if a >= 0 and a >= 1:
            out[i - 1] = (a - 1, float(C[i - 1, a - 1]), float(R[i - 1, a - 1])); j = a - 1
        else:
            jj = -a - 1 if a < 0 else 0; out[i - 1] = (-1, 9.0, 0.0); j = jj
    return out


def rec(tag, runs=RUNS):
    f = f'{CACHE}/tof_{tag}.npz'
    if os.path.exists(f):
        z = np.load(f); return {k: z[k] for k in z.files}
    rows = []
    for l in open(f'{runs}/{tag}.jsonl'):
        if '"tofz"' not in l: continue
        try: r = json.loads(l)
        except ValueError: continue
        if r.get('tofz') is None or r.get('head') is None: continue
        rows.append(r)
    n = len(rows)
    T = np.zeros(n); CLS = np.zeros((n, 64), np.int8); RNG = np.zeros((n, 64), np.float32); P = np.zeros((n, 64, 3), np.float32)
    O = np.zeros((n, 3)); D = np.zeros((n, 64, 3), np.float32); RES = np.zeros((n, 64), np.float32); AMB = np.zeros(n, np.int16)
    for k, r in enumerate(rows):
        h = r['head']; L = level_from_gravity(h['gravity']); s = L @ np.asarray(h['tof_pos'], float)
        above = s[2] + h['trunk_h']; d = (L @ qmat(h['tof_quat']) @ B.T).T
        ox, oy, oyaw = r['odom']; c, sn = math.cos(oyaw), math.sin(oyaw); Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
        T[k] = r['sim_t']; O[k] = [ox + c * s[0] - sn * s[1], oy + sn * s[0] + c * s[1], above]; D[k] = (Rz @ d.T).T
        z = r['tofz']
        used = np.zeros(64, bool)
        for key, kind, code in (('zd', 'd', 3), ('zf', 'f', 1), ('zh', 'h', 2)):
            for (j, res, rr), p in zip(_match(z.get(key, []), s, d, above, kind, used.copy()), z.get(key, [])):
                if j < 0: AMB[k] += 1; continue
                used[j] = True
                if code == 3: rr = above / max(-d[j, 2], 1e-6)
                CLS[k, j] = code; RNG[k, j] = rr; RES[k, j] = res
                pl = s + rr * d[j]; pl[2] = above + rr * d[j, 2]
                P[k, j] = [ox + c * pl[0] - sn * pl[1], oy + sn * pl[0] + c * pl[1], pl[2] if code != 3 else 0.0]
    os.makedirs(CACHE, exist_ok=True)
    out = dict(t=T, cls=CLS, rng=RNG, P=P, O=O, D=D, res=RES, amb=AMB)
    np.savez_compressed(f, **out)
    return out


COS_HALF = math.cos(math.radians(2.8))   # half the beam spacing (5.6 deg)


TOLF = (0.15, 0.10)   # 'free before' margin: earlier range beyond the point by >= a + b * dist
TOLS = (0.05, 0.03)   # 'same surface' margin


def still_score(Tf, k, j, back=(3, 10)):
    """free-space consistency of cell j at ToF row k vs rows k-back[1]..k-back[0]: for each earlier row the beam whose ray passes
    within half a beam spacing of this cell's point: same surface (range within 0.05 m + 3%) -> consistent; the earlier ray went
    through the point's place (range longer, or nofloor = no return there) -> changed (free before); earlier range shorter -> changed
    (something in front before). Earlier beams with no class = cannot tell. -> (n consistent, n changed)"""
    c = Tf['cls'][k, j]
    if c not in (1, 2): return 0, 0
    p = Tf['P'][k, j].astype(float); nc = nm = 0
    for m in range(max(0, k - back[1]), max(0, k - back[0] + 1)):
        if Tf['t'][k] - Tf['t'][m] > 1.0: continue
        v = p - Tf['O'][m]; dist = np.linalg.norm(v)
        if dist < 0.05: continue
        cs = Tf['D'][m] @ (v / dist); jj = int(np.argmax(cs))
        if cs[jj] < COS_HALF: continue
        cm = Tf['cls'][m, jj]
        if cm == 0: continue
        tf = TOLF[0] + TOLF[1] * dist; ts = TOLS[0] + TOLS[1] * dist
        if cm == 3:
            if Tf['rng'][m, jj] > dist + tf: nm += 1   # no return before the floor, and the floor lies beyond the point
            continue
        dr = Tf['rng'][m, jj] - dist
        if abs(dr) <= ts: nc += 1
        elif dr > tf: nm += 1                          # the earlier ray went through the point's place: free before
    return nc, nm


def row_at(Tf, sim_t, lag=0.0):
    """index of the newest ToF row with t <= sim_t + 0.02, or -1"""
    k = int(np.searchsorted(Tf['t'], sim_t + 0.02, side='right')) - 1
    return k if k >= 0 and sim_t - Tf['t'][k] < 0.25 else -1


def cells_px(Tf, k, Rc, C, K):
    """cells of ToF row k projected into a camera (Rc world-from-camera cv2 axes, C position) -> (u, v, zc) arrays (64,), valid mask"""
    P = Tf['P'][k].astype(float); X = (P - np.asarray(C, float)) @ np.asarray(Rc, float)
    z = X[:, 2]; ok = (Tf['cls'][k] > 0) & (z > 0.05)
    u = K[0, 0] * X[:, 0] / np.maximum(z, 1e-6) + K[0, 2]; v = K[1, 1] * X[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    ok &= (u >= 0) & (u < 360) & (v >= 0) & (v < 640)
    return u, v, z, ok


def footprint_px(Rc, K, rel=None):
    """approximate ToF footprint in the image: the square of the 45 deg cone (camera = ToF axes) -> (u0, v0, u1, v1)"""
    f = K[0, 0]; t = math.tan(math.radians(FOV / 2))
    return K[0, 2] - f * t, K[1, 2] - f * t, K[0, 2] + f * t, K[1, 2] + f * t


def blob_ev(Tf, sim_t, Rc, C, K, mask, dil_px=6, nrows=2):
    """ToF evidence for a blob (bool mask, full res 640x360) at a camera frame: cells of the newest nrows ToF rows that project into the
    blob (dilated dil_px) -> dict(nc cells, nf floor, nh hit, nd nofloor, ns still hits/floor (consistent, none changed), nm changed,
    dmin hit range, inside = blob centre inside the ToF square). nc == 0 -> unknown."""
    k = row_at(Tf, sim_t)
    ev = dict(nc=0, nf=0, nh=0, nd=0, ns=0, nm=0, dmin=None, k=k)
    if k < 0: return ev
    ys, xs = np.nonzero(mask)
    if len(xs) == 0: return ev
    x0, x1, y0, y1 = xs.min() - dil_px, xs.max() + dil_px, ys.min() - dil_px, ys.max() + dil_px
    for kk in range(max(0, k - nrows + 1), k + 1):
        if sim_t - Tf['t'][kk] > 0.25: continue
        u, v, z, ok = cells_px(Tf, kk, Rc, C, K)
        for j in np.where(ok & (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1))[0]:
            ui, vi = int(u[j]), int(v[j])
            a0, a1, b0, b1 = max(0, vi - dil_px), min(mask.shape[0], vi + dil_px + 1), max(0, ui - dil_px), min(mask.shape[1], ui + dil_px + 1)
            if not mask[a0:a1, b0:b1].any(): continue
            c = Tf['cls'][kk, j]; ev['nc'] += 1
            if c == 1: ev['nf'] += 1
            elif c == 2:
                ev['nh'] += 1; r = float(Tf['rng'][kk, j]); ev['dmin'] = r if ev['dmin'] is None else min(ev['dmin'], r)
            elif c == 3: ev['nd'] += 1
            if c in (1, 2) and kk == k:
                a, b = still_score(Tf, kk, j)
                if b > 0: ev['nm'] += 1
                elif a > 0: ev['ns'] += 1
    return ev


if __name__ == '__main__':
    for tag in sys.argv[1:]:
        Tf = rec(tag); n = len(Tf['t'])
        npts = (Tf['cls'] > 0).sum(); print(tag, 'rows', n, 'cells matched', int(npts), 'unmatched', int(Tf['amb'].sum()),
                                            'per row %.1f' % (npts / n), 'floor %.2f hit %.2f nofloor %.2f' % tuple((Tf['cls'] == c).mean() for c in (1, 2, 3)),
                                            'res p99 %.4f' % np.percentile(Tf['res'][Tf['cls'] > 0], 99), flush=True)


# ---------------------------------------------------------------------- T29 step 3: live ToF rows (same per-row code as rec())
def rec_row(r):
    """one nav row (with tofz + head) -> (t, cls(64), rng(64), P(64,3), O(3), D(64,3), res(64), amb) - the loop body of rec() verbatim"""
    CLS = np.zeros(64, np.int8); RNG = np.zeros(64, np.float32); P = np.zeros((64, 3), np.float32)
    RES = np.zeros(64, np.float32); amb = 0
    h = r['head']; L = level_from_gravity(h['gravity']); s = L @ np.asarray(h['tof_pos'], float)
    above = s[2] + h['trunk_h']; d = (L @ qmat(h['tof_quat']) @ B.T).T
    ox, oy, oyaw = r['odom']; c, sn = math.cos(oyaw), math.sin(oyaw); Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
    T = r['sim_t']; O = np.array([ox + c * s[0] - sn * s[1], oy + sn * s[0] + c * s[1], above]); D = (Rz @ d.T).T.astype(np.float32)
    z = r['tofz']
    used = np.zeros(64, bool)
    for key, kind, code in (('zd', 'd', 3), ('zf', 'f', 1), ('zh', 'h', 2)):
        for (j, res, rr), p in zip(_match(z.get(key, []), s, d, above, kind, used.copy()), z.get(key, [])):
            if j < 0: amb += 1; continue
            used[j] = True
            if code == 3: rr = above / max(-d[j, 2], 1e-6)
            CLS[j] = code; RNG[j] = rr; RES[j] = res
            pl = s + rr * d[j]; pl[2] = above + rr * d[j, 2]
            P[j] = [ox + c * pl[0] - sn * pl[1], oy + sn * pl[0] + c * pl[1], pl[2] if code != 3 else 0.0]
    return T, CLS, RNG, P, O, D, RES, amb


class TofLive:
    """ToF rows of a running nav log (LOG_TOF=1), read incrementally (complete lines only). .Tf = the rec() dict of all rows read so far
    (views of growing arrays). update(limit_t): rows with sim_t > limit_t are held back (REPLAY: no rows from after the frame's
    availability time; live: None = whatever the nav has written)."""
    def __init__(self, path, cap=40000):
        self.path = path; self.f = None; self.buf = b''; self.n = 0; self.pend = []
        self.A = dict(t=np.zeros(cap), cls=np.zeros((cap, 64), np.int8), rng=np.zeros((cap, 64), np.float32), P=np.zeros((cap, 64, 3), np.float32),
                      O=np.zeros((cap, 3)), D=np.zeros((cap, 64, 3), np.float32), res=np.zeros((cap, 64), np.float32), amb=np.zeros(cap, np.int16))
        self.Tf = {k: v[:0] for k, v in self.A.items()}; self.ms = 0.0

    def _add(self, row):
        k = self.n
        if k >= len(self.A['t']): return
        for key, val in zip(('t', 'cls', 'rng', 'P', 'O', 'D', 'res', 'amb'), row): self.A[key][k] = val
        self.n += 1

    def update(self, limit_t=None):
        import time as _tm
        t0 = _tm.perf_counter()
        if self.f is None:
            if not os.path.exists(self.path): return self.Tf
            self.f = open(self.path, 'rb')
        self.buf += self.f.read()
        *done, self.buf = self.buf.split(b'\n')
        for l in done:
            if b'"tofz"' not in l: continue
            try: r = json.loads(l)
            except ValueError: continue
            if r.get('tofz') is None or r.get('head') is None: continue
            self.pend.append(r)
        k0 = self.n
        while self.pend and (limit_t is None or self.pend[0]['sim_t'] <= limit_t):
            self._add(rec_row(self.pend.pop(0)))
        if self.n != k0: self.Tf = {k: v[:self.n] for k, v in self.A.items()}
        self.ms = (_tm.perf_counter() - t0) * 1000
        return self.Tf
