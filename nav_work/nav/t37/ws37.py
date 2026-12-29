"""t37/ws37.py: is the lock world-static? (T37 direction check, offline). Per tracked frame with a lock point and the same lock 10 frames
(0.67 s) earlier: wr = angular rate (deg/s) of the lock ray's WORLD direction, and fs = speed (m/s) of the lock's foot point on the floor
plane z=0 (ray through (u, bb bottom); only below the horizon, < 6 m). Camera pose: REALISTIC (t19/res/rs Rr_cv/Cr, sensor-model errors)
and TRUTH (Rt_cv/Ct). A static thing has wr ~ 0 (+ translation parallax) and fs ~ 0; the target moves when it moves.
Prints AUC (on vs wrong) and a gate table: drop a tracked frame when the lock has been world-static (wr < A and fs < B, or fs unknown and
wr < A) over the window; fk cost from t36 masks. Appends to res/sum37.md."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t37/res'
sys.path.insert(0, f'{N}/t36'); sys.path.insert(0, f'{N}/t18'); from fair36 import masks
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
FPX = 180 / np.tan(np.radians(22.5)); CX, CY = 179.5, 319.5; K = 10; OUT = []


def P(s=''):
    print(s); OUT.append(s)


def auc(a, b):   # P(a > b)
    a = np.asarray(a); b = np.asarray(b); x = np.r_[a, b]; r = x.argsort().argsort() + 1.0
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


R = {}
for pose in ('real', 'truth'):
    A = []
    for tag in TAGS:
        z = np.load(f'{O}/fr37_{tag}.npz'); n = len(z['trk']); rs = np.load(f'{N}/t19/res/rs_{tag}.npz')
        Rm, Cm = (rs['Rr_cv'], rs['Cr']) if pose == 'real' else (rs['Rt_cv'], rs['Ct'])
        rows = [json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_c3c.jsonl')][:n]
        U, V = z['U'], z['V']; bot = np.array([(r.get('bb') or [0, 0, 0, np.nan])[3] if r.get('bb') else np.nan for r in rows], float)
        d = np.stack([(U - CX) / FPX, (V - CY) / FPX, np.ones(n)], 1); dw = np.einsum('nij,nj->ni', Rm[:n], d); dw /= np.linalg.norm(dw, axis=1, keepdims=True)
        df = np.stack([(U - CX) / FPX, (bot - CY) / FPX, np.ones(n)], 1); fw = np.einsum('nij,nj->ni', Rm[:n], df)
        tt = -Cm[:n, 2] / np.where(fw[:, 2] < -1e-3, fw[:, 2], np.nan); fp = Cm[:n, :2] + tt[:, None] * fw[:, :2]
        fok = np.isfinite(tt) & (tt > 0) & (np.hypot(*(fp - Cm[:n, :2]).T) < 6)
        wr = np.full(n, np.nan); fs = np.full(n, np.nan); ts = z['sim_t']
        for i in range(K, n):
            j = i - K
            if not (z['trk'][i] and z['trk'][j] and z['ep'][i] == z['ep'][j]): continue
            dt = max(ts[i] - ts[j], 1e-3)
            if np.isfinite(dw[i]).all() and np.isfinite(dw[j]).all(): wr[i] = np.degrees(np.arccos(np.clip(dw[i] @ dw[j], -1, 1))) / dt
            if fok[i] and fok[j]: fs[i] = np.hypot(*(fp[i] - fp[j])) / dt
        k3, fk, fk2, mov = masks(z['vis'], z['speed'])
        A.append(dict(tag=tag, trk=z['trk'], on=z['on'], W=z['trk'] & ~z['on'], wr=wr, fs=fs, fk=fk, mov=mov, rate=z['rate']))
    R[pose] = A
    on = np.concatenate([a['wr'][a['on']] for a in A]); w = np.concatenate([a['wr'][a['W']] for a in A])
    onm = np.concatenate([a['wr'][a['on'] & a['mov']] for a in A]); ons = np.concatenate([a['wr'][a['on'] & ~a['mov']] for a in A])
    fon = np.concatenate([a['fs'][a['on']] for a in A]); fw_ = np.concatenate([a['fs'][a['W']] for a in A])
    g = lambda x: x[np.isfinite(x)]
    P(f'\n## World-static lock check, pose {pose} (window {K} frames)\n')
    P(f'- world-direction rate wr deg/s: on-target median {np.median(g(on)):.1f} (target moving {np.median(g(onm)):.1f}, still {np.median(g(ons)):.1f}), '
      f'wrong median {np.median(g(w)):.1f}; AUC on>wrong {auc(g(on), g(w)):.2f} (moving target only {auc(g(onm), g(w)):.2f}); defined on {len(g(on))}/{len(on)} on, {len(g(w))}/{len(w)} wrong')
    P(f'- foot speed fs m/s: on median {np.median(g(fon)):.2f}, wrong median {np.median(g(fw_)):.2f}; AUC {auc(g(fon), g(fw_)):.2f}; defined {len(g(fon))} on, {len(g(fw_))} wrong')
    T = sum(int(a['trk'].sum()) for a in A); W = sum(int(a['W'].sum()) for a in A)
    fk0 = sum(int(a['fk'].sum()) for a in A); fkon0 = sum(int((a['fk'] & a['on']).sum()) for a in A)
    P('\n| gate: drop when wr < A deg/s and (fs < B m/s or fs unknown) | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled |\n|---|---|---|---|---|---|---|')
    for Aa, Bb in ((2, 0.05), (3, 0.08), (5, 0.1), (8, 0.15)):
        rw = ro = rf = Tn = Wn = 0; am = []
        for a in A:
            d_ = a['trk'] & (a['wr'] < Aa) & ~(a['fs'] >= Bb)
            rw += int((d_ & a['W']).sum()); ro += int((d_ & a['on']).sum()); rf += int((d_ & a['on'] & a['fk']).sum())
            tn = int((a['trk'] & ~d_).sum()); wn = int((a['W'] & ~d_).sum()); Tn += tn; Wn += wn; am.append(100 * wn / max(tn, 1))
        P(f'| A {Aa} B {Bb} | {rw} ({100*rw/W:.1f}) | {ro} | {rf} | {100*Wn/Tn:.1f} | {np.mean(am):.1f} | {100*(fkon0-rf)/fk0:.1f} |')
open(f'{O}/sum37.md', 'a').write('\n'.join(OUT) + '\n')
