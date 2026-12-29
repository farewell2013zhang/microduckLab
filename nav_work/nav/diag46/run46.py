"""diag46/run46.py TAG [tru]: per-window truth (camera, target) + t45c rerun with oracle regions. See HANDOFF.md.
Out diag46/out/TAG.d46{.tru}.jsonl. Chosen t45c h4 params. tru -> TRUEC=1 translation (as t45c .tru)."""
import sys, os, json, time, math
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2, mujoco
cv2.setNumThreads(1)
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
sys.path.insert(0, f'{N}/t45c'); sys.path.insert(0, f'{N}/seg44')
import grow45c as C
import render44 as R4
B = C.B
tag = sys.argv[1]; TRU = len(sys.argv) > 2 and sys.argv[2] == 'tru'
D45 = f'{N}/diag45/out'; RUNS = f'{N}/t34/runs'; OUT = f'{N}/diag46/out'
PS = C.pset(open(f'{N}/t45c/res/chosen.txt').read().split()[2]); PS.update(C.pset(os.environ.get('PX'))); PP = dict(C.P_DEF); PP.update(PS)
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]]); f = K[0, 0]
seed = int(tag.split('_s')[-1])
Z = np.load(f'{D45}/{tag}.pose45.npz'); T = Z['sim_t']; n = len(T)
CE = Z['Ct'] if TRU else B.emul_C(Z['Ce'], T, 4545 + seed, sig=0.0007)
S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
CS = json.load(open(f'{D45}/{tag}.cases45.json'))['cases']
DEP = np.load(f'{D45}/{tag}.depth45.npz'); DIDX = {int(i): j for j, i in enumerate(DEP['idx'])}
ROWS = {}
for l in open(f'{D45}/{tag}.look45.jsonl'):
    r = json.loads(l); ROWS[r['ci']] = {x['k']: x for x in r['rows']}
mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json')); m, cid = R4.build(mv); d = mujoco.MjData(m)
st, Str, Squ, Sjt = R4.reads(tag); mt, mx, my, myaw = R4.mover_track(tag)
OFF = -0.006; WIN = (0.5, 1.0)


def cam(t, freeze=None):
    """true camera (Rcv world-from-cam cv axes, C), trunk pos; freeze = head joint values (4) to hold"""
    t = float(np.clip(t, st[0], st[-1])); q = Squ(t); q /= np.linalg.norm(q)
    jt = Sjt(t).copy()
    if freeze is not None: jt[5:9] = freeze
    d.qpos[:3] = Str(t); d.qpos[3:7] = q; d.qpos[7:21] = jt
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    Rm = d.cam_xmat[cid].reshape(3, 3).copy()
    return np.stack([Rm[:, 1], Rm[:, 0], -Rm[:, 2]], 1), d.cam_xpos[cid].copy(), Str(t).copy(), Sjt(t)[5:9].copy()


def ang(Ra, Rb): return math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def proj(X, R, Cc):
    q = (X - Cc) @ R
    return np.array([f * q[0] / q[2] + K[0, 2], f * q[1] / q[2] + K[1, 2]]), q[2]


def mcentre(t):
    return np.array([np.interp(t, mt, mx), np.interp(t, mt, my), mv['size'][2] / 2])


def mask(k): return R4.mask_of(S, k) if S['npx'][k] > 0 and S['pok'][k] else np.zeros((640, 360), bool)


def cover(mk): return mk[:640, :352].reshape(40, 16, 22, 16).mean((1, 3))


cache = {}
def rgb_at(i):
    if i not in cache:
        cache[i] = cv2.cvtColor(cv2.imread(f'{RUNS}/{tag}_frames/{i:06d}.jpg'), cv2.COLOR_BGR2RGB)
        if len(cache) > 60: cache.pop(next(iter(cache)))
    return cache[i]


def wstart(i0): return next((k for k in range(i0, min(n, i0 + 40)) if Z['we'][k] < PP['WMAX']), None)


def wframes(ws):
    fr = []; walk = 0
    for k in range(ws, n):
        if T[k] - T[ws] > WIN[-1] + 1e-6: break
        walk = walk + 1 if Z['vb'][k] > 0.08 else 0
        if walk >= 5: break
        fr.append(k)
    return fr


def camstats(fr, ws):
    """true camera motion over each window"""
    out = {}
    P = {k: cam(T[k] + OFF) for k in fr}; hz = P[ws][3]
    PF = {k: cam(T[k] + OFF, freeze=hz) for k in fr}
    # time since stop / last fast turn
    k = ws;
    while k > 0 and Z['vb'][k - 1] <= 0.08: k -= 1
    k2 = ws
    while k2 > 0 and Z['wt'][k2 - 1] <= 20: k2 -= 1
    out['since_stop'] = round(float(T[ws] - T[k]), 2); out['since_turn'] = round(float(T[ws] - T[k2]), 2)
    for W in WIN:
        ks = [k for k in fr if T[k] - T[ws] <= W + 1e-6]; e = ks[-1]
        Cs = np.array([P[k][1] for k in ks]); Ts = np.array([P[k][2] for k in ks]); Cf = np.array([PF[k][1] for k in ks])
        dC = Cs - Cs[0]; dT = Ts - Ts[0]
        u = dC[-1] / max(np.linalg.norm(dC[-1]), 1e-9)
        lin = np.linalg.norm(dC - np.outer(dC @ u, u), axis=1) if np.linalg.norm(dC[-1]) > 1e-6 else np.linalg.norm(dC, axis=1)
        hj = np.degrees(np.array([P[k][3] for k in ks]))
        se = np.array([CE[k] for k in ks]); te = np.array([Z['Ct'][k] for k in ks])
        out[f'W{int(W * 10)}'] = dict(
            T=round(float(T[e] - T[ws]), 3), nf=len(ks), nallow=int(sum(Z['we'][k] < PP['WMAX'] for k in ks)),
            dC=round(1e3 * float(np.linalg.norm(dC[-1])), 2), dCmax=round(1e3 * float(np.linalg.norm(dC, axis=1).max()), 2),
            lin=round(1e3 * float(lin.max()), 2), dTr=round(1e3 * float(np.linalg.norm(dT[-1])), 2),
            dTrmax=round(1e3 * float(np.linalg.norm(dT, axis=1).max()), 2),
            dCf=round(1e3 * float(np.linalg.norm(Cf[-1] - Cf[0])), 2),
            dR=round(ang(P[ks[0]][0], P[e][0]), 3), dRmax=round(max(ang(P[ks[0]][0], P[k][0]) for k in ks), 3),
            dRf=round(ang(PF[ks[0]][0], PF[e][0]), 3),
            head=round(float((hj.max(0) - hj.min(0)).max()), 2), wtmax=round(float(Z['wt'][ks].max()), 1),
            semax=round(1e3 * float(np.linalg.norm((se - se[0]) - (te - te[0]), axis=1).max()), 2))
    return out, P


def target_truth(fr, ws, P):
    out = {}
    m0 = mask(ws); c0 = np.argwhere(m0).mean(0)[::-1] if m0.any() else None
    for W in WIN:
        ks = [k for k in fr if T[k] - T[ws] <= W + 1e-6]; e = ks[-1]
        Rs, Cs_ = P[ws][0], P[ws][1]; Re_, Ce_ = P[e][0], P[e][1]
        Xs, Xe = mcentre(T[ws] + OFF), mcentre(T[e] + OFF)
        ue, ze = proj(Xe, Re_, Ce_); us, zs = proj(Xs, Re_, Ce_); u0, z0 = proj(Xs, Rs, Cs_)
        own = ue - us; camv = us - u0
        # translation-only parallax of a static point at the target (rotation of the end camera)
        par = proj(Xs, Re_, Ce_)[0] - proj(Xs, Re_, Cs_)[0]
        t = Re_.T @ (Ce_ - Cs_); x, y = (us - K[:2, 2]) / f
        p = -f * np.array([t[0] - x * t[2], t[1] - y * t[2]])
        cosep = float(abs(own @ p) / max(np.linalg.norm(own) * np.linalg.norm(p), 1e-12)) if np.linalg.norm(p) > 1e-9 else None
        me = mask(e); npx = np.array([S['npx'][k] for k in ks]); hull = np.array([Z['hull'][k] for k in ks])
        ce = np.argwhere(me).mean(0)[::-1] if me.any() else None
        r0 = math.sqrt(m0.sum() / math.pi); r1 = math.sqrt(me.sum() / math.pi)
        border = 0
        for k in (ws, e):
            if S['npx'][k] > 0:
                x0, y0, x1, y1 = S['mb'][k]; border = max(border, int(x0 <= 0 or y0 <= 0 or x1 >= 359 or y1 >= 639))
        cv0 = cover(m0)
        out[f'W{int(W * 10)}'] = dict(
            own=round(float(np.linalg.norm(own)), 2), own_uv=[round(float(a), 2) for a in own],
            zoom=round(float(r0 * (zs / ze - 1)), 2), depth=round(float(zs), 3), camv=round(float(np.linalg.norm(camv)), 2),
            par=round(float(np.linalg.norm(par)), 3), par1m=round(float(np.linalg.norm(p)), 3), cosep=None if cosep is None else round(cosep, 3),
            cshift=None if ce is None or c0 is None else round(float(np.linalg.norm(ce - c0)), 2), dr=round(r1 - r0, 2), r0=round(r0, 1),
            vis=round(float(np.median(np.where(hull > 0, np.minimum(npx / np.maximum(hull, 1), 1.0), (npx >= 40).astype(float)))), 3), npxmin=int(npx.min()), border=border,
            tsp=round(float(np.median(Z['tspeed'][ks])), 3), pure0=int((cv0 >= 0.5).sum()), touch0=int((cv0 > 0).sum()))
    return out


def still_truth(fr, ws, P, u, v, i0):
    out = {}
    j = DIDX.get(i0); dep = None
    if j is not None:
        dm = DEP['dep'][j].astype(float); iy, ix = int(np.clip(v / 4, 0, 159)), int(np.clip(u / 4, 0, 89))
        dep = float(np.median(dm[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2]))
    for W in WIN:
        ks = [k for k in fr if T[k] - T[ws] <= W + 1e-6]; e = ks[-1]
        if dep is None or not np.isfinite(dep) or dep <= 0: out[f'W{int(W * 10)}'] = dict(depth=None); continue
        Rs, Cs_ = P[ws][0], P[ws][1]; Re_, Ce_ = P[e][0], P[e][1]
        X = Cs_ + Rs @ (dep * np.array([(u - K[0, 2]) / f, (v - K[1, 2]) / f, 1.0]))
        tot = proj(X, Re_, Ce_)[0] - np.array([u, v]); par = proj(X, Re_, Ce_)[0] - proj(X, Re_, Cs_)[0]
        # parallax the sensor translation error would fake (difference of the sensor and true translation over the window)
        se = (CE[e] - CE[ws]) - (Z['Ct'][e] - Z['Ct'][ws]); fake = proj(X, Re_, Ce_ + se)[0] - proj(X, Re_, Ce_)[0]
        out[f'W{int(W * 10)}'] = dict(depth=round(dep, 3), tot=round(float(np.linalg.norm(tot)), 2), par=round(float(np.linalg.norm(par)), 3),
                                      fake=round(float(np.linalg.norm(fake)), 3))
    return out


def run_case(ci, c):
    ws = wstart(c['i0'])
    if ws is None: return dict(ci=ci, kind=c['kind'], why='nostand')
    rw = ROWS.get(ci, {}).get(ws)
    if rw is None or not (-8 <= rw['u'] < 368 and -8 <= rw['v'] < 648): return dict(ci=ci, ws=ws, kind=c['kind'], why='nopoint')
    fr = wframes(ws); allowed = set(fr) if os.environ.get('ALLOWALL') == '1' else {k for k in fr if Z['we'][k] < PP['WMAX']}
    cs, P = camstats(fr, ws)
    tt = target_truth(fr, ws, P) if c['kind'] == 'synT' else still_truth(fr, ws, P, rw['u'], rw['v'], c['i0'])
    L2 = C.Look3(K, PS); TR = C.Tracks3(PP); zone = None; pairs = {'own': [], 'ora': [], 'oru': []}; infos = []; regs = []; fl = []
    zst = {}
    for k in fr:
        L2.push(k, T[k], rgb_at(k), Z['Re'][k], CE[k], ws, allowed)
        if zone is None: zone, zkind = B.outline_zone(L2.buf[-1][6], rw['u'], rw['v'], rw['r'], PP)
        else: zone = L2.follow(zone)
        if k in allowed and len(L2.lags) >= 2:
            if L2.ego(C.rho_init(K, PP, Z['Re'][k], CE[k])):
                mvt = L2.tiles3(); ver = TR.update(L2, mvt, k, T[k]); zt = B.zone_tiles(zone)
                for q in ver:
                    if (q['mask'] & zt).any(): regs.append(round(float(T[k] - T[ws]), 3))
                own, inf = C.own_pairs(L2, zone)
                for (L, D, sg, p3, sT) in own: pairs['own'].append((T[k], T[k - L], D, sg, p3, sT))
                if inf.get('spread') is not None: infos.append((T[k], inf['spread'], inf['border']))
                mk = mask(k); cvr = cover(mk); fr_ = dict(t=round(float(T[k] - T[ws]), 3))
                z = cv2.resize(zone.astype(np.uint8), (360, 640), interpolation=cv2.INTER_NEAREST) > 0; ztu = B.tilemask(z) & L2.tested
                fr_['zt'] = int(ztu.sum()); fr_['zpure'] = int((ztu & (cvr >= 0.5)).sum()); fr_['zon'] = int((ztu & (cvr > 0)).sum())
                fr_['ov'] = round(float((z & mk).sum()) / max(int(z.sum()), 1), 3)
                for key, sel in (('ora', (cvr >= 0.5) & L2.tested), ('oru', cvr >= 0.5)):
                    if sel.sum() >= 1:
                        for L in L2.lags:
                            e_ = L2.E[L]; D = 2.0 * np.median(e_['d'][sel], 0); pp = 2.0 * np.median(e_['p'][sel], 0)
                            pairs[key].append((T[k], T[k - L], (float(D[0]), float(D[1]), 0.0), max(0.2, 2.0 * e_['sig']), (float(pp[0]), float(pp[1]), 0.0), e_['sT']))
                fr_['ntest'] = int(((cvr >= 0.5) & L2.tested).sum()); fr_['npure'] = int((cvr >= 0.5).sum())
                fl.append(fr_)
        if k in (fr[0],) or T[k] - T[ws] <= WIN[0] + 1e-6: zst['e5'] = (k, np.packbits(zone).tolist(), zone.shape)
        if k == fr[0]: zst['s'] = (k, np.packbits(zone).tolist(), zone.shape)
    res = {}
    for W in WIN:
        tW = T[ws] + W + 1e-6; iw = [x for x in infos if x[0] <= tW]
        info = dict(spread=float(np.median([x[1] for x in iw])) if iw else 0.0, border=int(np.median([x[2] for x in iw]) >= 1) if iw else 1)
        r = {}
        for key in pairs:
            pw = [p for p in pairs[key] if p[0] <= tW]
            v, s_ = C.epi_decide(pw, PP, info if key == 'own' else dict(spread=1.0, border=0))
            r[key] = dict(v=v, **{x: s_.get(x) for x in ('J', 'At', 'zt', 'se', 'rho', 'srho', 'a', 'thr', 'res', 'ep', 'Pn', 'why')})
            if s_.get('X'): r[key]['X0'] = round(float(np.hypot(*s_['X'][0][:2])), 2)
        r['tile'] = any(t_ <= W + 1e-6 for t_ in regs)
        r['comb'] = 'ok' if (r['own']['v'] == 'ok' or r['tile']) else r['own']['v']
        res[f'W{int(W * 10)}'] = r
    return dict(ci=ci, ws=ws, kind=c['kind'], lab=c.get('lab'), i0=c['i0'], u=rw['u'], v=rw['v'], zkind=zkind, cam=cs, tgt=tt, res=res,
                fl=fl, zst=zst, nallow=len(allowed), nfr=len(fr))


if __name__ == '__main__':
    t0 = time.time(); ONLY = os.environ.get('ONLY')
    idx = [i for i, c in enumerate(CS) if c['kind'] in ('synT', 'synS')] if not ONLY else [int(x) for x in ONLY.split(',')]
    sfx = ('.tru' if TRU else '') + os.environ.get('SFX', '')
    with open(f'{OUT}/{tag}.d46{sfx}.jsonl', 'w') as fo:
        for ci in idx: fo.write(json.dumps(run_case(ci, CS[ci]), default=float) + '\n')
    print(tag, sfx, 'cases', len(idx), f'{time.time() - t0:.0f}s', flush=True)
