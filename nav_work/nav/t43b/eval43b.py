"""t43b/eval43b.py SET OUT [VARIANTS]: T43b offline check of the RELATIVE motion test (rel43b) against em43's absolute test (emo43 +
gate43 verdict with the em43 setting) on the SAME tracked frames, same inputs (frames, sensor step, lock masks of the EMO=log replay).
SET: new | old (twin, rows t43b/out/TAG.trk_rp_lg.jsonl == c3c, masks TAG.emask_lg.npz, labels t28/sc/frames_TAG_rp_c3c_v38.npz,
sensor pose t19/res/rs_TAG.npz Rr/Cr as REALSTEP=real) | sim:DOMAIN (vision-sim held-out S, rows == c3m3, labels t31|t34/sc/
KEY_S_c3m3.npz, unknown truth frames left out).
Frames: tracked frames with a lock mask and camera turn w < 60 deg/s (w = sensor step rotation / dt, as emo43). Right = trk & on,
wrong = trk & ~on. VARIANTS: comma list of rel43b parameter overrides 'name=K:V;K:V' (default one variant 'base').
Out OUT.npz: per frame rows (set index, i, cls, w, em43 verdict, reason, ms em, then per variant: verdict, reason, ms, rel43b.vec
(NV numbers: evidence summary for post-hoc verdict settings, tune43b.py)). Prints nothing much."""
import sys, os, json, time, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t43'); sys.path.insert(0, f'{N}/t43b'); sys.path.insert(0, f'{N}/t36')
import emo43, gate43 as G, ana43 as A, rel43b as RL
SET, OUT = sys.argv[1], sys.argv[2]
VAR = [('base', {})]
if len(sys.argv) > 3 and sys.argv[3]:
    VAR = []
    for v in sys.argv[3].split(','):
        nm, _, kv = v.partition('=')
        d = {}
        for x in filter(None, kv.split(';')):
            k, val = x.split(':'); d[k] = type(RL.RP[k])(float(val)) if not isinstance(RL.RP[k], tuple) else tuple(int(a) for a in val.split('/'))
        VAR.append((nm, d))
PE = dict(G.P_DEF); PE.update(MF=0.2, NMIN=3, LAGREE=1, NBG=20)
POSE = os.environ.get('POSE', 'sensor')
VC = {'move': 1, 'still': 2, None: 0}
REASONS = ['', 'nomask', 'out', 'near', 'nocand', 'noref', 'short', 'mixed', 'aper', 'nocon', 'occ', 'wide', 'nolag']
Kfull = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
MAXF = int(os.environ.get('MAXF', '0'))   # dev: at most this many frames per recording (evenly spaced)


def unpack(m, H2, W2): return np.unpackbits(m)[:H2 * W2].reshape(H2, W2).astype(bool)


def run_rec(si, frames_iter, rows, masks, cls, K, wsel):
    """frames_iter yields (i, rgb, sim_t, gap, rel, stp, normal, height) for every frame in order (may skip unneeded ones);
    cls: per frame 1 right / 0 wrong / -1 not evaluated"""
    E = RL.RelMotion(K); res = []; last = -10
    need = set()
    for i in np.nonzero(cls >= 0)[0]:
        if i in masks and wsel(i): need.add(int(i))
    if MAXF and len(need) > MAXF:
        s = sorted(need); need = set(s[k] for k in np.linspace(0, len(s) - 1, MAXF).astype(int))
    pre = set()
    for i in need: pre.update(range(i - 16, i + 1))
    for (i, rgb, st, gap, rel, stp, normal, height) in frames_iter(pre):
        if i not in pre: continue
        if i != last + 1: E.buf.clear(); gap = True
        last = i
        E.push(rgb, st, gap, rel, stp)
        if i in need and rows[i].get('bb'):
            bb = rows[i]['bb']; om = unpack(masks[i], E.H2 if hasattr(E, 'H2') else 320, 180)
            fd = E.foot_depth(0.5 * (bb[0] + bb[2]), bb[3], normal, height) if bb[3] < rgb.shape[0] - 2 else None
            zmin = max(0.25, 0.7 * fd) if fd is not None else 0.5
            t0 = time.perf_counter(); ev = E.evidence(om, zmin); t1 = time.perf_counter()
            ve, re_ = G.verdict(dict(ev=ev, fd=fd), PE)
            r = [si, i, cls[i], E.w, VC[ve], REASONS.index(re_ or ''), (t1 - t0) * 1000]
            for nm, d in VAR:
                p = dict(RL.RP); p.update(d)
                t2 = time.perf_counter(); evr = E.evidence_rel(om, zmin, p); t3 = time.perf_counter()
                vr, rr = RL.verdict_rel(evr, fd, p)
                r += [VC[vr], REASONS.index(rr or ''), (t3 - t2) * 1000]
                r += RL.vec(evr, fd, p)
            res.append(r)
        E.commit()
    return res


ALL = []; names = []
if SET in ('new', 'old'):
    for si, tag in enumerate(A.tags(SET)):
        if not os.path.exists(f'{N}/t43b/out/{tag}.emask_lg.npz'): continue
        rows = [json.loads(l) for l in open(f'{N}/t43b/out/{tag}.trk_rp_lg.jsonl')]
        z = np.load(f'{N}/t43b/out/{tag}.emask_lg.npz'); masks = dict(zip(z['i'].tolist(), z['m']))
        lb = np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v38.npz'); on, trk = lb['on'].astype(bool), lb['trk'].astype(bool)
        rs = np.load(f'{N}/t19/res/rs_{tag}.npz'); R, C = (rs['Rr_cv'], rs['Cr']) if POSE == 'sensor' else (rs['Rt_cv'], rs['Ct'])
        st = rs['sim_t']; n = min(len(rows), len(on), len(R))
        cls = np.full(n, -1); cls[trk[:n] & on[:n]] = 1; cls[trk[:n] & ~on[:n]] = 0
        dt = np.r_[1.0, np.diff(st)]; gapv = np.r_[True, np.abs(dt[1:] - 0.06) > 0.01]
        wv = np.zeros(n)
        for i in range(1, n): wv[i] = np.degrees(np.arccos(np.clip((np.trace(R[i].T @ R[i - 1]) - 1) / 2, -1, 1))) / max(dt[i], 1e-3)

        def fr_it(pre, tag=tag, R=R, C=C, st=st, gapv=gapv, n=n):
            for i in sorted(pre):
                if i < 1 or i >= n: continue
                bgr = cv2.imread(f'{N}/t9/runs/{tag}_frames/{i:06d}.jpg')
                yield (i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), st[i], bool(gapv[i]), R[i].T @ R[i - 1], R[i].T @ (C[i - 1] - C[i]),
                       R[i].T @ np.array([0, 0, -1.0]), float(C[i][2]))
        ALL += run_rec(si, fr_it, rows, masks, cls, Kfull, lambda i, wv=wv: wv[i] < 60 and not gapv[i]); names.append(tag)
        print(tag, len(ALL), flush=True)
else:
    dom = SET.split(':')[1]
    sys.path.insert(0, f'{N}/t31'); sys.path.insert(0, f'{N}/t34'); os.environ.setdefault('T31_TEX', f'{N}/t34/tex')
    import sim31, sim34  # noqa
    import fair36 as F
    T = np.load(f'{N}/t36/res/simtruth36.npz')
    for si, q in enumerate(sim31.seqs(dom)):
        k = q.replace('/', '__'); f = f'{N}/t43b/out/{k}_S.emask_lg.npz'; rf = f'{N}/t43b/out/{k}_S.trk_lg43b.jsonl'
        if not os.path.exists(f) or not os.path.exists(rf): continue
        rows = [json.loads(l) for l in open(rf)]
        z = np.load(f); masks = dict(zip(z['i'].tolist(), z['m']))
        lab = f'{N}/{"t34" if dom == "long" else "t31"}/sc/{k}_S_c3m3.npz'
        lb = np.load(lab); on, trk = lb['on'].astype(bool), lb['trk'].astype(bool); unk = T[f'{k}|unk'].astype(bool)
        n = min(len(rows), len(on)); cls = np.full(n, -1); cls[trk[:n] & on[:n]] = 1; cls[trk[:n] & ~on[:n] & ~unk[:n]] = 0
        K = np.asarray(sim31.K(q), float)
        W = {}

        def fr_it(pre, q=q, W=W):
            prev_t = None
            for fr in sim31.frames(q, 'S'):
                i = fr['i']
                if i in pre:
                    yield (i, cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB), fr['sim_t'], fr['gap'], fr['rel'], fr['stp'], fr['normal'], fr['height'])
        # sim: turn rate known only while streaming -> select all, band later from the logged w
        ALL += run_rec(si, fr_it, rows, masks, cls, K, lambda i: True); names.append(k)
        print(k, len(ALL), flush=True)
X = np.array(ALL, float)
np.savez(OUT, X=X, names=np.array(names), var=np.array([v[0] for v in VAR]), reasons=np.array(REASONS))
print('saved', OUT, X.shape)
