"""strip2.py SEED...: step G strip method with the real camera pose per frame (design 054 17.18; strip.py assumed a level
camera at 0.25 m, wrong: the camera pitches down 11-25 deg). Data: GDATA=3 recordings (stepG_cam3/sSEED + g/gx3_sSEED.jsonl
with the logged head pose; cam.py, checked against the true map by chk_cam.py).
Strip cells: azimuth 1 deg x elevation rows ELS (+8 .. -45 deg, level frame).
Colour map (own SLAM map, frames >= GAP s before the query, every FSTEP-th, pixels every 6 px): each pixel's world ray,
ray-cast along its azimuth in the own map: meets the floor before the first obstacle (- 5 cm) -> that FLOOR cell;
else meets the obstacle at height z (0..0.64 m) -> that OBSTACLE cell, height band z / 0.08. Running Lab mean.
Query strip: spin frames (odometry heading), each cell from the frame that sees it nearest its image centre column.
Predicted strip at candidate p: per column, origin p + camera forward offset, camera height = query mean; first obstacle
at r: elevation below the floor distance -> floor cell colour, else the obstacle cell's band at the ray height.
Units / score / static prior / search: as strip.py (regions one unit each, weight = prior; boundaries 2x).
Writes strip2_sSEED.npz rows (q, score, second, pos_err, head_err, drift_pos, drift_head, coloured_cells, score_at_truth)."""
import sys, os, json, math, numpy as np, cv2
ARGV = sys.argv[1:]
os.environ['GDATA'] = '3'
_s = open('/Users/samsung-pc/MicroduckLab/nav_work/nav/g7/strip.py').read()
sys.argv = ['x']
exec(_s[:_s.index('for seed in map(int, argv):')])
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from cam import cam_pose, pix_dir, project, CX, CY, level, qmat
F2 = F
ELS = np.radians(np.linspace(8, -45, int(os.environ.get('NR', '27'))))
NR = len(ELS)
NB = 8; BH = 0.08
QR = float(os.environ.get('QR', '0.12')); COV = float(os.environ.get('COV', '0.6'))


def load_grid3(seed):
    if os.environ.get('ORACLE', '0') == '1':  # DIAGNOSTIC: the true map at 5 cm (obstacle if any true 1 cm cell is), truth frame
        T = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
        o = T['occ'][:700 // 5 * 5, :900 // 5 * 5].reshape(140, 5, 180, 5).any((1, 3))
        g = np.where(o, 1, 0).astype(np.uint8)
        return g, dict(h=140, w=180, res=0.05, x0=float(T['x0']), y0=float(T['y0'])), np.eye(2), np.zeros(2), 0.0
    b = open(f'{NAV}/g/gx3_s{seed}.jsonl.slam.grid', 'rb').read(); nl = b.index(b'\n')
    h = json.loads(b[:nl]); g = np.frombuffer(b[nl + 1:], np.uint8).reshape(h['h'], h['w'])
    S = json.load(open(f'{NAV}/g/gx3_s{seed}.jsonl.slam.json')); N = [n for n in S['nodes'] if n['truth']]
    P = np.array([n['pose'][:2] for n in N]); Q = np.array([n['truth'][:2] for n in N])
    pc, qc = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); Rm = (U @ Vt).T
    th = math.atan2(Rm[1, 0], Rm[0, 0]); t = qc - Rm @ pc
    return g, h, Rm, t, th


def frames3(seed):
    CAM = CAMD(seed)
    R = [json.loads(l) for l in open(LOGF(seed)) if l.startswith('{"d_odom')]
    R = [r for r in R if 'head' in r]
    wall = np.array([r['wall'] for r in R])
    fr = []
    for n, w in (l.split() for l in open(f'{CAM}/index.txt')):
        k = int(np.argmin(abs(wall - float(w))))
        if abs(wall[k] - float(w)) < 0.2:
            fr.append((f'{CAM}/{n}.jpg', R[k]['truth'], R[k]['odom'], R[k]['head'], float(w)))
    return fr


def ray_first(g, h, ox, oy, ang):
    """per ray (arrays): range of the first obstacle from (ox, oy) along ang (inf: unknown / off map first / none), cell"""
    X = ox[:, None] + np.cos(ang)[:, None] * RS; Y = oy[:, None] + np.sin(ang)[:, None] * RS
    v = blocked(g, h, X, Y)
    stop = (v == 1) | (v == 3)
    k = np.argmax(stop, 1); n = np.arange(len(ang))
    r = np.where(stop.any(1) & (v[n, k] == 1), RS[k], np.inf)
    i = np.floor((X[n, k] - h['x0']) / h['res']).astype(int); j = np.floor((Y[n, k] - h['y0']) / h['res']).astype(int)
    return r, i, j


class ColourMap3:
    def __init__(self, g, h):
        self.g, self.h = g, h
        self.fs = np.zeros(g.shape + (3,)); self.fn = np.zeros(g.shape)
        self.os = np.zeros(g.shape + (NB, 3)); self.on = np.zeros(g.shape + (NB,))
        uu, vv = np.meshgrid(np.arange(3, 360, 6), np.arange(3, 640, 6)); self.uu, self.vv = uu.ravel(), vv.ravel()

    def add(self, im_lab, C, Rwc):
        d = pix_dir(Rwc, self.uu, self.vv); d /= np.linalg.norm(d, axis=1, keepdims=True)
        hor = np.hypot(d[:, 0], d[:, 1]); az = np.arctan2(d[:, 1], d[:, 0]); tz = d[:, 2] / np.maximum(hor, 1e-6)
        n = len(az)
        r, oi, oj = ray_first(self.g, self.h, np.full(n, C[0]), np.full(n, C[1]), az)
        gd = np.where(tz < -1e-3, C[2] / np.maximum(-tz, 1e-6), np.inf)
        col = im_lab[self.vv, self.uu]
        fl = gd < r - 0.05
        if fl.any():
            x = C[0] + np.cos(az[fl]) * gd[fl]; y = C[1] + np.sin(az[fl]) * gd[fl]
            i = np.floor((x - self.h['x0']) / self.h['res']).astype(int); j = np.floor((y - self.h['y0']) / self.h['res']).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < self.h['w']) & (j < self.h['h'])
            np.add.at(self.fs, (j[ok], i[ok]), col[fl][ok]); np.add.at(self.fn, (j[ok], i[ok]), 1)
        z = C[2] + r * tz
        ob = ~fl & np.isfinite(r) & (z >= 0) & (z < NB * BH) & (oi >= 0) & (oj >= 0) & (oi < self.h['w']) & (oj < self.h['h'])
        if ob.any():
            b = (z[ob] / BH).astype(int)
            np.add.at(self.os, (oj[ob], oi[ob], b), col[ob]); np.add.at(self.on, (oj[ob], oi[ob], b), 1)

    def snapshot(self):
        """means; a cell without colour takes the mean of its 5x5 neighbourhood (holes from thick / scattered map cells)"""
        FILL = int(os.environ.get('FILL', '5'))
        def fill(S, N):
            M = S / np.maximum(N, 1)[..., None]
            if FILL <= 1:
                return M, N.copy()
            k = (FILL, FILL)
            Sb = np.stack([cv2.blur(S[..., c].astype(np.float32), k, borderType=cv2.BORDER_CONSTANT) for c in range(3)], -1)
            Nb = cv2.blur(N.astype(np.float32), k, borderType=cv2.BORDER_CONSTANT)
            hole = (N < 1) & (Nb > 0)
            M[hole] = Sb[hole] / Nb[hole][:, None]
            N2 = N.copy(); N2[hole] = 1
            return M, N2
        FM, FN = fill(self.fs, self.fn)
        OMs, ONs = zip(*[fill(self.os[:, :, b], self.on[:, :, b]) for b in range(NB)])
        return FM, FN, np.stack(OMs, 2), np.stack(ONs, 2)


def obstacle_colour(OM, ON, j, i, b):
    """band b colour, else the nearest coloured band of that cell (within 2 bands)"""
    for db in (0, -1, 1, -2, 2):
        bb = b + db
        if 0 <= bb < NB and ON[j, i, bb] >= 1:
            return OM[j, i, bb], True
    return None, False


def predict3(g, h, CMs, PR, p, hc, fo):
    FM, FN, OM, ON = CMs
    ang = np.radians(np.arange(360))
    ox = p[0] + fo * np.cos(ang); oy = p[1] + fo * np.sin(ang)
    r, oi, oj = ray_first(g, h, ox, oy, ang)
    P = np.full((NR, 360, 3), np.nan, np.float32); W = np.zeros((NR, 360), np.float32)
    tz = np.tan(ELS)
    gd = np.where(tz < -1e-3, hc / np.maximum(-tz, 1e-6), np.inf)
    for k in range(360):
        fl = gd < r[k]
        if fl.any():
            x = ox[k] + math.cos(ang[k]) * gd[fl]; y = oy[k] + math.sin(ang[k]) * gd[fl]
            i = np.floor((x - h['x0']) / h['res']).astype(int); j = np.floor((y - h['y0']) / h['res']).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < h['w']) & (j < h['h'])
            rr = np.where(fl)[0][ok]; ok2 = FN[j[ok], i[ok]] >= 1
            P[rr[ok2], k] = FM[j[ok][ok2], i[ok][ok2]]; W[rr[ok2], k] = 0.8
        if np.isfinite(r[k]) and 0 <= oj[k] < h['h'] and 0 <= oi[k] < h['w']:
            for e in np.where(~fl)[0]:
                z = hc + r[k] * tz[e]
                if z < 0 or z >= NB * BH:
                    continue
                c, ok = obstacle_colour(OM, ON, oj[k], oi[k], int(z / BH))
                if ok:
                    P[e, k] = c; W[e, k] = PR[oj[k], oi[k]]
    return P, W


def query3(frs):
    """frs: (lab image, Rwc with odometry heading). Strip in odometry bearings."""
    az = np.radians(np.arange(360)); A, E = np.meshgrid(az, ELS)
    D = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    best = np.full(len(D), np.inf); S = np.full((len(D), 3), np.nan, np.float32)
    for im, Rwc in frs:
        uv, ok = project(np.zeros(3), Rwc, D)
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] <= 359) & (uv[:, 1] >= 0) & (uv[:, 1] <= 639)
        c = np.abs(uv[:, 0] - CX)
        m = ok & (c < best)
        if m.any():
            u = np.round(uv[m, 0]).astype(int); v = np.round(uv[m, 1]).astype(int)
            S[m] = im[v, u]; best[m] = c[m]
    return S.reshape(NR, 360, 3)


SCORER = os.environ.get('SCORER', 'units')


def _blur(S):
    m = ~np.isnan(S[..., 0]); S0 = np.nan_to_num(S)
    num = np.stack([cv2.blur(np.ascontiguousarray(S0[..., c]), (3, 3)) for c in range(3)], -1); den = cv2.blur(m.astype(np.float32), (3, 3))
    out = num / np.maximum(den, 1e-6)[..., None]; out[~m] = np.nan
    return out


def sc_grad(Q, P):
    """edges: correlation of the horizontal and vertical colour steps of the two strips (3x3 smoothed), where both known"""
    Qb, Pb = _blur(Q), _blur(P); s = 0.0; n = 0.0
    for ax in (0, 1):
        gq = np.diff(Qb, axis=ax); gp = np.diff(Pb, axis=ax)
        ok = ~np.isnan(gq[..., 0]) & ~np.isnan(gp[..., 0])
        a, b = gq[ok].ravel(), gp[ok].ravel()
        s += float((a * b).sum()); n += math.sqrt(float((a * a).sum()) * float((b * b).sum())) + 1e-6
    return s / n


def search3(g, h, CMs, PR, Qo, est_off_deg, steps, hc, fo, hwin=None, hstep=2.0):
    hwin = HWIN if hwin is None else hwin
    res = []
    for p in steps:
        P, W = predict3(g, h, CMs, PR, p, hc, fo)
        U = units(P, W) if SCORER != 'grad' else None
        for o in np.arange(est_off_deg - hwin, est_off_deg + hwin + 1e-9, hstep):
            Q = shift(Qo, o)
            qk = ~np.isnan(Q[..., 0]); cov = (qk & ~np.isnan(P[..., 0])).sum() / max(qk.sum(), 1)
            sc = sc_grad(Q, P) if SCORER == 'grad' else score(Q, P, W, U)
            res.append((sc * min(1.0, cov / COV), p[0], p[1], o))
    return res


def vis(S):
    S2 = np.nan_to_num(S.copy(), nan=0); S2[..., 0] *= 255 / 100; S2[..., 1:] += 128
    im = cv2.cvtColor(np.clip(S2, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    im[np.isnan(S[..., 0])] = (60, 0, 60)
    return cv2.resize(im[:, ::-1], (1080, NR * 6), interpolation=cv2.INTER_NEAREST)


if __name__ == '__main__' or True:
    for seed in map(int, ARGV):
        g, h, Rm, t, th = load_grid3(seed)
        PR = prior_map(g)
        fr = frames3(seed)
        sp = spins([(f[0], f[1], f[2]) for f in fr])
        walls = np.array([f[4] for f in fr])
        pm_all = np.array([Rm.T @ (np.array(f[1][:2]) - t) for f in fr]); hm_all = np.array([f[1][2] - th for f in fr])
        print(f's{seed}: {len(fr)} frames, {len(sp)} spins', flush=True)
        qsel = [int(x) for x in os.environ.get('QS', '').split(',') if x] or list(range(len(sp)))
        CMo = ColourMap3(g, h); k_next = 0
        rows = []
        for qi in sorted(qsel, key=lambda q: sp[q][0]):
            a, b = sp[qi]
            while k_next < len(fr) and walls[k_next] <= walls[a] - GAP:
                if k_next % FSTEP == 0:
                    C, Rwc = cam_pose(fr[k_next][3], pm_all[k_next][0], pm_all[k_next][1], hm_all[k_next])
                    CMo.add(lab(cv2.imread(fr[k_next][0])), C, Rwc)
                k_next += 1
            CMs = CMo.snapshot()
            frs, hcs, fos = [], [], []
            od = np.array([fr[k][2][:2] for k in range(a, b + 1)]); cen = np.median(od, 0)
            near = [a + m for m in np.where(np.hypot(*(od - cen).T) <= QR)[0]]
            for k in near:
                C, Rwc = cam_pose(fr[k][3], 0.0, 0.0, fr[k][2][2])
                frs.append((lab(cv2.imread(fr[k][0])), Rwc)); hcs.append(C[2]); fos.append(np.hypot(C[0], C[1]))
            hc, fo = float(np.mean(hcs)), float(np.mean(fos))
            Qo = query3(frs)
            off_true = math.degrees(float(np.angle(np.mean([np.exp(1j * (fr[k][1][2] - th - fr[k][2][2])) for k in near]))))
            p_true = pm_all[near].mean(0)
            if DRIFT:
                dh = rng.uniform(20, 45) * rng.choice([-1, 1]); a_ = rng.uniform(0, 2 * math.pi); dr = rng.uniform(0.3, 1.0)
            else:
                dh, a_, dr = 0.0, 0.0, 0.0
            est = p_true + dr * np.array([math.cos(a_), math.sin(a_)]); est_off = off_true + dh
            coarse = [est + (dx, dy) for dx in np.arange(-WIN, WIN + 1e-9, 0.2) for dy in np.arange(-WIN, WIN + 1e-9, 0.2) if dx * dx + dy * dy <= WIN * WIN]
            coarse = [p for p in coarse if free_ok(g, h, p)]
            R1 = search3(g, h, CMs, PR, Qo, est_off, coarse, hc, fo)
            R1.sort(key=lambda x: -x[0]); top = R1[0]
            sec = max([x[0] for x in R1 if math.hypot(x[1] - top[1], x[2] - top[2]) > 0.5 or abs((x[3] - top[3] + 180) % 360 - 180) > 20], default=0)
            R2 = []
            for s0, x0, y0, o0 in R1[:6]:
                ps = [np.array([x0 + dx, y0 + dy]) for dx in (-0.1, -0.05, 0, 0.05, 0.1) for dy in (-0.1, -0.05, 0, 0.05, 0.1)]
                R2 += search3(g, h, CMs, PR, Qo, o0, [p for p in ps if free_ok(g, h, p)], hc, fo, hwin=2, hstep=1.0)
            best = max(R2 + [top], key=lambda x: x[0])
            pe = math.hypot(best[1] - p_true[0], best[2] - p_true[1]); he = (best[3] - off_true + 180) % 360 - 180
            s_true = search3(g, h, CMs, PR, Qo, off_true, [p_true], hc, fo, hwin=0)[0][0]; P, W = predict3(g, h, CMs, PR, p_true, hc, fo)
            ncol = int((CMs[1] >= 1).sum() + (CMs[3].sum(2) >= 1).sum())
            rows.append((qi, best[0], sec, pe, he, dr, dh, ncol, s_true))
            print(f's{seed} q{qi}: best {best[0]:.3f} second {sec:.3f} at truth {s_true:.3f}; pos err {pe:.2f} heading err {he:.1f} '
                  f'(drift {dr:.2f} m {dh:.0f} deg); cam h {hc:.3f} fwd {fo:.3f}; query frames {len(near)}/{b - a + 1}; coloured cells {ncol}', flush=True)
            if DRAW:
                Pb, _ = predict3(g, h, CMs, PR, np.array(best[1:3]), hc, fo)
                out = np.vstack([vis(shift(Qo, off_true)), vis(P), vis(shift(Qo, best[3])), vis(Pb)])
                for kk, txt in enumerate(('query (true heading)', 'predicted at truth', 'query (found heading)', f'predicted at found (pos err {pe:.2f} m, heading err {he:.1f} deg)')):
                    cv2.putText(out, txt, (5, kk * NR * 6 + 14), 0, 0.45, (255, 255, 255), 1)
                cv2.imwrite(f'strip2_s{seed}_q{qi}{os.environ.get("TAG", "")}.png', out)
        np.savez(f'strip2_s{seed}{os.environ.get("TAG", "")}.npz', P=np.array(rows, float))
