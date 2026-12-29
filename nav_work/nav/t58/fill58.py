"""t58/fill58.py: truth pose gap fill (T58 step 1). The twin 'cs' truth reads (trunk pos + quat + 14 joints) come every 60 ms, but 120 ms on
34-41 % of frames. Each cs record also carries 'h' = robotd state samples (wall ns, head yaw joint hy, odom x y yaw, trunk height th, gravity in
the trunk frame, ...), polled ~every 20-35 ms; a NEW state appears every ~60 ms of wall time, and 1-2 new states lie inside each 120 ms read gap.
Reconstruction from a state: trunk yaw = odom yaw, roll/pitch from gravity, xy = odom xy, z = th, head yaw joint = hy. At every read the
residual to the truth (rotation r_i = q_true conj(q_rec), offsets for position / hy) is computed and interpolated between reads, so the filled
pose equals the truth at every read and only the SHAPE inside a gap comes from the h states. Other 13 joints: spline of the reads (as render44).
State sim time: the h state equal to read i = last h sample before the read's m0 (anchor). Wall clock -> sim time is too irregular (twin runs
0.66-1.42x real time, 15-20 ms residual), but states come on the 60 ms sim grid: a 120 ms gap with exactly one new state between its anchors
gets it at the midpoint; gaps with 2+ states keep the spline (drop-one / time-map tests, results in res/t58.md step 1).
pose_fn(tag) -> (st_aug, Str, Squ, Sjt, info) with the same interface as render44.reads (cubic splines over reads + filled gap states)."""
import sys, os, json, numpy as np
FILL2 = int(os.environ.get('FILL2', '0'))   # 1: also gaps with 2 states, placed at 1/3 and 2/3 (test only)
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import render44 as R4
RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/runs'


def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0); w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2], -1)
def qc(q): return q * np.array([1, -1, -1, -1])
def q_rec(yaw, g):
    g = np.asarray(g, float); g = g / np.linalg.norm(g, axis=-1, keepdims=True)
    th = np.arcsin(np.clip(g[..., 0], -1, 1)); ph = np.arctan2(-g[..., 1], -g[..., 2])
    cz, sz, cy, sy, cx, sx = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(th / 2), np.sin(th / 2), np.cos(ph / 2), np.sin(ph / 2)
    return np.stack([cz*cy*cx + sz*sy*sx, cz*cy*sx - sz*sy*cx, cz*sy*cx + sz*cy*sx, sz*cy*cx - cz*sy*sx], -1)   # ZYX
def ang(r): return np.degrees(2 * np.arccos(np.clip(np.abs(r[..., 0]), 0, 1)))
def slerp(a, b, u):
    if a @ b < 0: b = -b
    d = np.clip(a @ b, -1, 1); w = np.arccos(d)
    if w < 1e-9: return a
    return (np.sin((1 - u) * w) * a + np.sin(u * w) * b) / np.sin(w)


def load(tag):
    rows = []
    for l in open(f'{RUNS}/{tag}.jsonl'):
        if '"cs"' not in l: continue
        try: c = json.loads(l)['cs']
        except ValueError: continue
        rows.append(c)
    return rows


def pose_fn(tag, verbose=True):
    rows = load(tag); H = {}
    for c in rows:
        for h in c.get('h') or []: H[h[0]] = h
    ks = np.array(sorted(H), np.int64)
    hy = np.array([H[k][1] for k in ks]); od = np.array([H[k][2] for k in ks]); th = np.array([H[k][3] for k in ks]); gv = np.array([H[k][4] for k in ks])
    key = np.c_[hy, od, th, gv]; new = np.r_[True, np.any(key[1:] != key[:-1], 1)]
    sid = np.cumsum(new) - 1; first = ks[new]   # state id per sample, first appearance wall ns of each state
    S_hy, S_od, S_th, S_gv = hy[new], od[new], th[new], gv[new]; S_od = S_od.copy(); S_od[:, 2] = np.unwrap(S_od[:, 2])
    ok = [c for c in rows if c.get('st') is not None and c.get('tq')]
    st = np.array([c['st'] for c in ok]); m0 = np.array([c['m0'] for c in ok], np.int64)
    tr = np.array([c['trunk'] for c in ok]); qu = np.array([c['q'] for c in ok]); jt = np.array([c['tq'][:14] for c in ok])
    o = np.argsort(st, kind='stable'); st, m0, tr, qu, jt = st[o], m0[o], tr[o], qu[o], jt[o]
    u, k = np.unique(st, return_index=True); st, m0, tr, qu, jt = st[k], m0[k], tr[k], qu[k], jt[k]
    for i in range(1, len(qu)):
        if qu[i] @ qu[i - 1] < 0: qu[i] = -qu[i]
    # anchor: state of read i = state of the last h sample before m0
    j = np.searchsorted(ks, m0, side='right') - 1; good = j >= 0
    rs = np.where(good, sid[j.clip(0)], -1)
    hy_ok = good & (np.abs(S_hy[rs.clip(0)] - jt[:, 7]) < 1e-6)
    # residuals at reads
    yaw_rd = S_od[rs.clip(0), 2]; qr = q_rec(yaw_rd, S_gv[rs.clip(0)]); rr = qmul(qu, qc(qr)); rr *= np.sign(rr[:, :1])
    pr = np.c_[S_od[rs.clip(0), :2], S_th[rs.clip(0)]]; po = tr - pr; ho = jt[:, 7] - S_hy[rs.clip(0)]
    rmov = ang(qmul(rr[1:], qc(rr[:-1]))); pmov = np.linalg.norm(np.diff(po, axis=0), axis=1)
    info = dict(reads=len(st), hy_match=float(hy_ok.mean()), r_step_deg_p50_p99=np.percentile(rmov, [50, 99]).round(3).tolist(),
                pos_off_step_mm_p50_p99=(np.percentile(pmov, [50, 99]) * 1e3).round(2).tolist(), r_abs_deg_p50=float(np.median(ang(rr))))
    # filled states inside gaps > 0.1 s (both anchors valid and consistent)
    add_t, add_tr, add_q, add_j = [], [], [], []; ngap = nfill = 0
    for i in range(len(st) - 1):
        if st[i + 1] - st[i] < 0.1 or not (hy_ok[i] and hy_ok[i + 1]) or rs[i + 1] <= rs[i] + 1 or ang(qmul(rr[i + 1], qc(rr[i]))) > 0.5: ngap += st[i + 1] - st[i] >= 0.1; continue
        ngap += 1
        if rs[i + 1] - rs[i] != 2 and not (FILL2 and rs[i + 1] - rs[i] == 3): continue   # T58: only gaps with exactly ONE new state (85-97 % of the 120 ms gaps); it sits on the 60 ms sim grid
        for s in range(rs[i] + 1, rs[i + 1]):
            uu = (s - rs[i]) / (rs[i + 1] - rs[i]); t = st[i] + uu * (st[i + 1] - st[i])   # wall-time placement tested worse than the spline (drop-one test, res/t58.md)
            if not (st[i] + 0.005 < t < st[i + 1] - 0.005): continue
            q = qmul(slerp(rr[i], rr[i + 1], uu), q_rec(S_od[s, 2], S_gv[s])); q /= np.linalg.norm(q)
            if q @ qu[i] < 0: q = -q
            p = np.r_[S_od[s, :2], S_th[s]] + (1 - uu) * po[i] + uu * po[i + 1]
            jj = np.array([np.interp(t, st[max(0, i - 2):i + 4], jt[max(0, i - 2):i + 4, n]) for n in range(14)])
            jj[7] = S_hy[s] + (1 - uu) * ho[i] + uu * ho[i + 1]
            add_t.append(t); add_tr.append(p); add_q.append(q); add_j.append(jj); nfill += 1
    info.update(gaps=int(ngap), filled_states=nfill)
    if add_t:
        T2 = np.r_[st, add_t]; o2 = np.argsort(T2, kind='stable')
        T2 = T2[o2]; TR2 = np.r_[tr, np.array(add_tr)][o2]; Q2 = np.r_[qu, np.array(add_q)][o2]; J2 = np.r_[jt, np.array(add_j)][o2]
        isread = np.r_[np.ones(len(st), bool), np.zeros(len(add_t), bool)][o2]
        # non-head joints: keep the reads' cubic spline values at the filled times (as render44)
        Sj = R4.CubicSpline(st, jt, axis=0)
        for n in np.nonzero(~isread)[0]:
            v = Sj(T2[n]); v[7] = J2[n, 7]; J2[n] = v
        for n in range(1, len(Q2)):
            if Q2[n] @ Q2[n - 1] < 0: Q2[n] = -Q2[n]
    else: T2, TR2, Q2, J2 = st, tr, qu, jt
    if verbose: print(tag, info, flush=True)
    return T2, R4.CubicSpline(T2, TR2, axis=0), R4.CubicSpline(T2, Q2, axis=0), R4.CubicSpline(T2, J2, axis=0), dict(info, st_reads=st)


if __name__ == '__main__':
    for t in sys.argv[1:]: pose_fn(t)
