"""t7/load.py: shared loaders for design 055 T7 offline (a run recorded by t7/run_t7.sh with LOG_CAMSYNC=1 + rec_cam.py).

load(tag) -> dict:
  rows:   jsonl rows (sim_t0, truth, follow, cs)
  R:      robotd states, sorted by t_ns, deduped: arrays t_ns, hy (head yaw joint), odom (n,3), th, grav (n,3), tpos (n,3), tq (n,4)
  T:      truth at each row: st (sim time of the body read), mono (CLOCK_MONOTONIC ns, middle of the read), hy_true (joint 7),
          trunk (n,3), yaw (n,) true trunk yaw, quat (n,4)
  F:      saved frames: idx, sim_t (render sim time), recv_mono (ns), path
  mono2sim / sim2mono: linear map fitted on the body reads (the twin runs ~1x real time)
"""
import json, os, numpy as np

RUNS = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7/runs'


def yaw_q(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def load(tag, runs=RUNS):
    rows = []
    for l in open(f'{runs}/{tag}.jsonl'):
        if '"cs"' in l:
            try: rows.append(json.loads(l))
            except ValueError: pass
    H = {}
    for r in rows:
        for h in r['cs']['h']:
            H[h[0]] = h
    ks = sorted(H)
    R = dict(t_ns=np.array(ks, np.int64), hy=np.array([H[k][1] for k in ks]), odom=np.array([H[k][2] for k in ks]),
             th=np.array([H[k][3] for k in ks]), grav=np.array([H[k][4] for k in ks]), tpos=np.array([H[k][5] for k in ks]),
             tq=np.array([H[k][6] for k in ks]))
    ok = [r for r in rows if r['cs'].get('st') is not None and r['cs'].get('tq')]
    T = dict(st=np.array([r['cs']['st'] for r in ok]), mono=np.array([(r['cs']['m0'] + r['cs']['m1']) / 2 for r in ok]),
             hy_true=np.array([r['cs']['tq'][7] for r in ok]), trunk=np.array([r['cs']['trunk'] for r in ok]),
             quat=np.array([r['cs']['q'] for r in ok]), mover=[(r.get('follow') or {}).get('mover_w') for r in ok],
             rows=ok)
    T['yaw'] = np.unwrap(np.array([yaw_q(q) for q in T['quat']]))
    # mono -> sim: robust line (the twin's sim/wall ratio ~1.000)
    A = np.stack([np.ones(len(T['st'])), (T['mono'] - T['mono'][0]) / 1e9], 1)
    c = np.linalg.lstsq(A, T['st'], rcond=None)[0]
    for _ in range(3):
        res = T['st'] - A @ c
        k = np.abs(res - np.median(res)) < 3 * 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-4
        c = np.linalg.lstsq(A[k], T['st'][k], rcond=None)[0]
    m0 = T['mono'][0]
    mono2sim = lambda m: c[0] + c[1] * (np.asarray(m, float) - m0) / 1e9
    sim2mono = lambda s: m0 + (np.asarray(s, float) - c[0]) / c[1] * 1e9
    res = T['st'] - mono2sim(T['mono'])
    T['fit_res_ms'] = res * 1e3
    T['fit'] = c
    # frames
    ix = np.loadtxt(f'{runs}/{tag}_frames/index.txt', dtype=np.int64)
    st = np.loadtxt(f'{runs}/stamps_{tag}.txt')
    port = ix[0, 0]
    d = {int(a[1]): a[3] for a in st[st[:, 0] == port]}
    dw = {int(a[1]): a[4] for a in st[st[:, 0] == port]}
    off = float(np.median(ix[:, 4] - ix[:, 3]))  # CLOCK_REALTIME - CLOCK_MONOTONIC (ns), from the recorder
    sv = ix[(ix[:, 2] >= 0)]
    keep = np.array([int(s) in d for s in sv[:, 1]])
    sv = sv[keep]
    F = dict(idx=sv[:, 2], sim_t=np.array([d[int(s)] for s in sv[:, 1]]), recv_mono=sv[:, 3].astype(np.int64),
             stamp_mono=np.array([dw[int(s)] * 1e9 - off for s in sv[:, 1]]),
             path=[f'{runs}/{tag}_frames/{i:06d}.jpg' for i in sv[:, 2]])
    return dict(rows=rows, R=R, T=T, F=F, mono2sim=mono2sim, sim2mono=sim2mono)


def robotd_at(R, t_ns):
    """robotd state interpolated at t_ns (array) -> dict of arrays (head dict fields for g7/cam.py)"""
    t = np.asarray(t_ns, float); tt = R['t_ns'].astype(float)
    def li(a):
        a = np.asarray(a, float)
        if a.ndim == 1: return np.interp(t, tt, a)
        return np.stack([np.interp(t, tt, a[:, j]) for j in range(a.shape[1])], -1)
    od = R['odom'].copy(); od[:, 2] = np.unwrap(od[:, 2])
    q = R['tq'].copy()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0: q[i] = -q[i]
    qi = li(q); qi /= np.linalg.norm(qi, axis=-1, keepdims=True)
    return dict(hy=li(R['hy']), odom=li(od), th=li(R['th']), grav=li(R['grav']), tpos=li(R['tpos']), tq=qi)


def latest_before(R, t_ns):
    """the newest robotd state with t_ns <= t (what a reader has at that moment, ignoring delivery delay)"""
    k = np.searchsorted(R['t_ns'], np.asarray(t_ns), side='right') - 1
    k = np.clip(k, 0, len(R['t_ns']) - 1)
    od = R['odom'].copy(); od[:, 2] = np.unwrap(od[:, 2])
    return dict(hy=R['hy'][k], odom=od[k], th=R['th'][k], grav=R['grav'][k], tpos=R['tpos'][k], tq=R['tq'][k], t_ns=R['t_ns'][k])
