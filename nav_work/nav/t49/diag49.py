"""t49/diag49.py: answers the user's questions with numbers (TUNE set only: s217 + s218; s233 never touched here).
`run K` (worker K of 2): per frame of every T47-missed and T47-found tune segment, the T48 FROZEN detector's bodies on the target with
every one-body sub-test, the per-lag body-vs-ring series with its measurement quality (valid share, photometric error, flow size, rotation
residual, sensor-vs-truth rotation error) -> out/diag/*.pkl.   `sum` -> printed summary (pasted into res/diag49.md)."""
import sys, os, json, pickle, collections, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t49'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/seg44')
import numpy as np, cv2
import ref46 as M, ref47 as Q, ref48 as R8, core48 as C
import render44 as R4
R8.X.update(dict(TRAJ2=1, TNONE=1, BIGZONE=1))        # T48 frozen
N = M.N; D = f'{N}/t49'; OUT = f'{D}/out/diag'; TUNE = ('t42v_l_s217', 't42v_l_s218')
K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)


def classify(m, d8, d16):
    a = m.sum(); i8 = (m & d8).sum(); i16 = (m & d16).sum()
    return bool(i8 >= 0.3 * a or i8 >= 75), bool(i16 < 0.1 * a)


def subtests(F, body):
    why = []; out = []
    for (lo, hi) in [(-8, 8), (-16, 16), (-30, 30)]:
        f = Q.body_motion(F, body, lo, hi)
        if f is None: why.append(f'win{hi}:none'); continue
        fl = []
        if f['z'] < Q.P2['VZ']: fl.append('z')
        if f['g'] < M.P['D0']: fl.append('g')
        if f['agree'] < Q.P2['VAGREE']: fl.append('agree')
        if f['dirr'] < M.P['DIRR']: fl.append('dirr')
        if f['grel'] < max(M.P['D0'], M.P['RFRAC'] * f['g']): fl.append('grel')
        if fl: why.append(f'win{hi}:' + '+'.join(fl))
        out.append((hi, f['z'], f['g'], f['grel'], f['agree'], f['dirr']))
    ok, bf, ws, ex = R8.verify(F, body)
    if ok is False and not any(w.startswith('win') for w in why): why.append('beforeafter')
    v = ex['vote']
    if v['w'] < 10: why.append('votew')
    if v['a'] > Q.P2['VAG'] * (v['w'] + v['a']): why.append('vote20')
    tj = ex['traj']
    if tj is None: why.append('traj:none')
    elif not tj['ok']:
        fl = []
        if tj['g'] < M.P['D0']: fl.append('g')
        if tj['r2'] < Q.P2['TR2']: fl.append('r2')
        if not fl: fl.append('rev')
        why.append('traj:' + '+'.join(fl))
    return ex['strict'], why, v, (None if tj is None else {k: tj[k] for k in ('g', 'r2', 'cos', 'ratio', 'gb', 'ga')}), out


def series_q(F, body, Rw, rot_err):
    """per lag: body-ring displacement (translation+zoom) + its standard error and measurement quality"""
    ys, xs = np.nonzero(body & F['tex']); ring = Q.ring_of(F, body); yr, xr = np.nonzero(ring)
    if len(xs) < 8 or len(yr) < 15: return None
    cx, cy = xs.mean(), ys.mean(); rad = max(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2).mean()), 1.0)
    def G(yy, xx):
        nx, ny = F['nx'][yy, xx], F['ny'][yy, xx]
        return np.stack([nx, ny, (nx * (xx - cx) + ny * (yy - cy)) / rad], 1)
    Gb, Gr = G(ys, xs), G(yr, xr); out = []
    for j in range(len(F['lag'])):
        vb = F['V'][j][ys, xs]; vr = F['V'][j][yr, xr]
        row = dict(lag=int(F['lag'][j]), tau=float(F['tau'][j]), fvb=float(vb.mean()), fvr=float(vr.mean()),
                   ph=float(Rw['ph'][j][ys, xs].mean()), fm=float(F['FM'][j][ys, xs].mean()), fmr=float(F['FM'][j][yr, xr].mean()),
                   om=float(np.degrees(np.linalg.norm(F['om'][j]))), roterr=float(rot_err[j]), sig=float(F['sig'][j]))
        if vb.sum() >= 8 and vr.sum() >= 12:
            sol = []
            for Gm, dd, ss, vv in ((Gb, F['D'][j][ys, xs], F['S'][j][ys, xs], vb), (Gr, F['D'][j][yr, xr], F['S'][j][yr, xr], vr)):
                A = Gm[vv]; u = np.linalg.lstsq(A, np.stack([dd[vv], ss[vv]], 1), rcond=None)[0]
                res = dd[vv] - A @ u[:, 0]; s2 = (res ** 2).sum() / max(vv.sum() - 3, 1)
                try: cov = np.linalg.inv(A.T @ A) * s2 * M.P['CORR']
                except np.linalg.LinAlgError: cov = np.eye(3) * 1e6
                sol.append((u, cov, float(np.sqrt(s2))))
            row.update(r=(sol[0][0][:, 0] - sol[1][0][:, 0]).tolist(), ds=(0.5 * (sol[0][0][:, 1] + sol[1][0][:, 1])).tolist(),
                       se=np.sqrt(np.maximum(np.diag(sol[0][1] + sol[1][1]), 0)).tolist(), rmsb=sol[0][2], rmsr=sol[1][2])
        out.append(row)
    return out


def rot_errors(clip, r, ks):
    Rt = clip.Z['Rt']; out = []
    for k in ks:
        Re_ = clip.R[k].T @ clip.R[r]; Rt_ = Rt[k].T @ Rt[r]
        out.append(np.degrees(np.arccos(np.clip((np.trace(Re_.T @ Rt_) - 1) / 2, -1, 1))))
    return out


def frame_diag(clip, f, S):
    Rw = C.raw(clip, f, store=False)
    F = C.frame_rel(clip, f, Rw)
    best = M.fit_pixels(F); regs, mv, cand = M.regions(F, best, clip.img(f))
    F['regs'] = [dict(mask=g['mask'], fit=g['fit'], npx=g['npx']) for g in regs]; F['cand'] = [dict(mask=g['mask'], fit=g['fit'], npx=g['npx']) for g in cand]
    tm = R4.mask_of(S, f) if clip.Z['npx'][f] > 0 else np.zeros((640, 360), bool)
    tmh = cv2.resize(tm.astype(np.uint8), (M.W, M.H), interpolation=cv2.INTER_NEAREST) > 0
    d8 = cv2.dilate(tmh.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tmh.astype(np.uint8), K17) > 0
    bm = M.P['BM']; band = np.zeros((M.H, M.W), bool); band[:bm + 2] = band[-bm - 2:] = True; band[:, :bm + 2] = band[:, -bm - 2:] = True
    tex = F['tex'] & tmh; lag = np.abs(F['lag'])
    re = rot_errors(clip, f, Rw['ks'])
    r = dict(f=f, npx=int(tmh.sum()), dist=float(clip.Z['dist'][f]), sp=float(clip.Z['tspeed'][f]), touch=bool((tmh & band).any()),
             tex=int(tex.sum()), vshort=float(F['V'][:, tex][lag <= 4].mean()) if tex.sum() else 0.0,
             vlong=float(F['V'][:, tex][lag >= 16].mean()) if tex.sum() else 0.0, mv=int((mv & d8).sum()),
             nseed=sum(classify(g['mask'], d8, d16)[0] for g in F['regs'] + F['cand']), roterr=re)
    lab, edge = Q.zones(F); bodies = []
    for kind in ('regs', 'cand'):
        for g in F[kind]:
            if not classify(g['mask'], d8, d16)[0]: continue
            body, _ = R8.fill_body(F, lab, edge, g['mask'], g['fit'])
            if body is None: bodies.append(dict(kind=kind, body=None)); continue
            if not classify(body, d8, d16)[0]: bodies.append(dict(kind=kind, body='off', iou=Q.iou(body, tmh))); continue
            strict, why, vote, tj, wins = subtests(F, body)
            bodies.append(dict(kind=kind, body=np.packbits(body), area=int(body.sum()), iou=Q.iou(body, tmh), strict=strict, why=why, vote=vote,
                               traj=tj, wins=wins, ser=series_q(F, body, Rw, re), touch=bool((body & band).any())))
    r['bodies'] = bodies
    return r


def segs():
    J = json.load(open(f'{N}/t47/res/eval47.json'))
    return [s for s in J['seg'] if s['tag'] in TUNE]


def run(K):
    os.makedirs(OUT, exist_ok=True); clips = {}; Ss = {}
    for i, s in enumerate(segs()):
        if i % 2 != K: continue
        fn = f"{OUT}/{s['tag']}_{s['f0']}.pkl"
        if os.path.exists(fn): continue
        tag = s['tag']
        if tag not in clips: clips[tag] = M.Clip(tag); Ss[tag] = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
        rows = [frame_diag(clips[tag], f, Ss[tag]) for f in range(s['f0'], s['f1'] + 1)]
        pickle.dump(dict(seg=s, rows=rows), open(fn, 'wb'))
    print('WORKER DONE', K, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(int(sys.argv[2]))
