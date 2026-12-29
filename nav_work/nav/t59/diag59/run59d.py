"""t59/diag59/run59d.py TAG A B W0 W1: DIAGNOSIS ONLY. Re-runs NEW (= V1w+W1+W2b, setup copied from t59/evalrun59.py) on the stored
chunk A..B of TAG in-process, with read-only instrumentation hooks (wrappers around module functions; no t58 / t53 file edited).
Records per frame: F summary (tex, mover px z map, per-lag noise sig, seed regions + fits), seed bodies (fill_body50 info, verify
windows / tests), con53 maps (con / cons / rho, residual series in a truth ROI), seed ownership exclusions, body_test calls, carry
steps, add_gate / W1 decisions, and the final tracks. Heavy per-pixel series only for frames W0..W1. Then checks the output regions
against t59/out/sets/sim/NEW/TAG_A_B.pkl bit-exactly. Output t59/diag59/out/TAG.diag.pkl"""
import sys, os, json, pickle, time, shutil, traceback
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t59'; ROOT = f'{D}/root'; DG = f'{D}/diag59'
tag, A, B, W0, W1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
T58 = f'{N}/t58'
sys.path.insert(0, f'{N}/seg44'); sys.path.insert(0, f'{N}/t53/e51'); sys.path.insert(0, T58)
import eval53 as EV
import seg53 as SG0, con53 as CN
assert EV.__file__.startswith(T58) and SG0.__file__.startswith(T58) and CN.__file__.startswith(T58)
# --- identical to t59/evalrun59.py (NEW)
base = dict(EV.FROZEN53['PS3']); SG0.PS3['CEXT'] = 0
cur = {k: v for k, v in SG0.PS3.items() if k not in ('V1', 'V1U', 'V1A', 'W1', 'W1DBG')}
diff = {k: (base.get(k), cur.get(k)) for k in set(base) | set(cur) if base.get(k) != cur.get(k)}
assert list(diff) == ['CEXT'] and cur['CEXT'] == 0, diff
SG0.PS3.update(V1=1, V1U=0, V1A=1); SG0.PS3['W1'] = 1; CN.CP['W2'] = 2
import ref46 as M, render44 as R4, ref51 as R9, ref47 as Q, core51 as C, lk51 as LK
M.N = ROOT; M.RUNS = f'{ROOT}/t53/runs'; EV.N = ROOT; R4.RUNS = f'{ROOT}/t34/runs'
KF0, KH0 = M.KF.copy(), M.KH.copy()
def setK(tag):
    p = f'{D}/vsim/K/{tag}.json'
    if os.path.exists(p):
        KF = np.array(json.load(open(p))['K'], float); KH = KF.copy(); KH[:2] /= M.S2
        KH[0, 2] = (KF[0, 2] + 0.5) / M.S2 - 0.5; KH[1, 2] = (KF[1, 2] + 0.5) / M.S2 - 0.5
    else: KF, KH = KF0, KH0
    M.KF = KF.copy(); M.KH = KH.copy()
sys.path.append(D); import truth59 as TR
print('NEW PS3', SG0.PS3, 'CP W2', CN.CP['W2'], 'X9', R9.X9, flush=True)

# ---------------- truth ROI (for heavy series only)
S = None; ROI = {}
REC = dict(F={}, bodies={}, fill={}, maps={}, maps2={}, excl={}, btest=[], carry=[], addg=[], w1=[], logs=[])
XS2F = {}
CUR = dict(f=None)
def heavy(f): return W0 <= f <= W1

# 1. build_F
_bF = C.build_F
def build_F(clip, r, cache=None, store=True):
    F = _bF(clip, r, cache, store)
    if r not in REC['F']:
        rec = dict(tex=F['tex'].copy(), zbest=F['zbest'].astype(np.float16), gbest=F['gbest'].astype(np.float16), mv=F['mv'].copy(),
                   sig=np.asarray(F['sig']).copy(), lag=np.asarray(F['lag']).copy(), tau=np.asarray(F['tau']).copy(),
                   regs=[dict(mask=g['mask'].copy(), npx=g['npx'], fit={k: v for k, v in g['fit'].items() if k in ('v', 'zoom', 'z', 'g', 'grel', 'dirr', 'agree', 'win', 'ok')}) for g in F['regs']],
                   cand=[dict(mask=g['mask'].copy(), npx=g['npx'], fit={k: v for k, v in g['fit'].items() if k in ('v', 'zoom', 'z', 'g', 'grel', 'dirr', 'agree', 'win', 'ok')}) for g in F['cand']],
                   nvalid=F['V'].sum(0).astype(np.int8), nvlag=np.array([v.sum() for v in F['V']]), ntex=int(F['tex'].sum()))
        if heavy(r):
            roi = ROI.get(r)
            if roi is not None and roi.any():
                ys, xs = np.nonzero(roi)
                rec['roi'] = dict(ys=ys, xs=xs, D=F['D'][:, ys, xs].astype(np.float16), S=F['S'][:, ys, xs].astype(np.float16), V=F['V'][:, ys, xs].copy(),
                                  FM=F['FM'][:, ys, xs].astype(np.float16), nx=F['nx'][ys, xs].astype(np.float16), ny=F['ny'][ys, xs].astype(np.float16))
            # whole-frame |D| per lag stats (background flow magnitude) and median |S|
            rec['medD'] = np.array([np.median(np.abs(F['D'][j][F['V'][j]])) if F['V'][j].sum() else 0 for j in range(len(F['lag']))])
        REC['F'][r] = rec
    return F
C.build_F = build_F

# 2. frame bodies, fill, verify
_fb50 = R9.fill_body50
def fill_body50(F, lab, edge, seed, fit):
    body, info = _fb50(F, lab, edge, seed, fit)
    REC['fill'].setdefault(F['r'], []).append(dict(seed=seed.copy(), body=None if body is None else body.copy(), info=info))
    return body, info
R9.fill_body50 = fill_body50
_ver = R9.verify
VER = []
def verify(F, body):
    ok, bestf, out, ex = _ver(F, body)
    VER.append(dict(wins=[{k: f.get(k) for k in ('win', 'z', 'g', 'grel', 'gse', 'agree', 'dirr', 'ok')} for f in out],
                    tests=ex.get('tests'), vote=ex.get('vote'), why=(ex.get('m50') or {}).get('why'),
                    traj=None if ex.get('traj') is None else {k: ex['traj'].get(k) for k in ('ok', 'g', 'z', 'chi2r') if k in ex['traj']}))
    return ok, bestf, out, ex
R9.verify = verify
_frb = R9.frame_bodies
def frame_bodies(F):
    VER.clear(); CUR['f'] = F['r']
    bl, lab, edge = _frb(F)
    vv = list(VER)
    REC['bodies'][F['r']] = [dict(kind=b['kind'], body=b['body'].copy(), ok=b['ok'], strict=b['strict'], vw=b['vw'], va=b['va'], dv=b['dv'].copy(),
                                   z=b['z'], area=b['area'], tests=b['tests'], m50why=(b['m50'] or {}).get('why') if b.get('m50') else None,
                                   ver=vv[i] if i < len(vv) else None) for i, b in enumerate(bl)]
    REC.setdefault('lab', {})[F['r']] = lab.astype(np.int32) if heavy(F['r']) else None
    return bl, lab, edge
R9.frame_bodies = frame_bodies

# 3. con53 maps
_maps = CN.maps
def maps(clip, F, v2=None, v2rot=None):
    CM = _maps(clip, F, v2, v2rot)
    r = F['r']; XS2F[id(CM['xs'])] = r
    key = 'maps' if not v2 else 'maps2'
    if r not in REC[key]:
        con = np.zeros((M.H, M.W), bool); cons = np.zeros((M.H, M.W), bool); rho = np.full((M.H, M.W), -1, np.float32)
        if len(CM['xs']):
            con[CM['ys'], CM['xs']] = CM['con']; cons[CM['ys'], CM['xs']] = CM['cons']; rho[CM['ys'], CM['xs']] = CM['rho']
        rec = dict(con=con, cons=cons, rho=rho.astype(np.float16), sel=CM['sel'].copy())
        if heavy(r) and len(CM['xs']):
            roi = ROI.get(r)
            if roi is not None:
                sel = roi[CM['ys'], CM['xs']]; idx = np.nonzero(sel)[0]
                rec['roi'] = dict(ys=CM['ys'][idx], xs=CM['xs'][idx], e=CM['e'][:, idx].copy(), tau=CM['tau'][:, idx].copy(), V=CM['V'][:, idx].copy(),
                                  D=CM['D'][:, idx].copy(), rho=CM['rho'][idx].copy(), con=CM['con'][idx].copy(), cons=CM['cons'][idx].copy(),
                                  glitch=CM['glitch'][idx].copy())
            # whole-frame tau median per lag (background tolerance)
            rec['tau_med'] = np.median(CM['tau'].astype(np.float32), 1); rec['tau_p90'] = np.percentile(CM['tau'].astype(np.float32), 90, 1)
        REC[key][r] = rec
    return CM
CN.maps = maps

# 4. seed ownership exclusions, body tests, add gate, W1
_se = CN.seed_excl
def seed_excl(CM, body, lab, strict_unknown=True, log=None):
    L = []
    ex = _se(CM, body, lab, strict_unknown, log=lambda s: L.append(s))
    # classify info is logged only via log: re-run with a capture
    REC['excl'].setdefault(XS2F.get(id(CM['xs'])), []).append(dict(body=body.copy(), ex=ex.copy(), log=L))
    return ex
CN.seed_excl = seed_excl
# seed_excl is called with log=None in seg53 -> our wrapper passes a capture; the function returns the same ex either way
_bt = CN.body_test
import inspect
def body_test(F, CM, body, band=2, log=None, excl=None):
    mv, info = _bt(F, CM, body, band, log, excl)
    st = inspect.stack()[1]
    REC['btest'].append(dict(f=XS2F.get(id(CM['xs'])), line=st.lineno, fn=st.function, area=int(body.sum()), mv=mv, info=dict(info),
                             body=body.copy() if heavy(XS2F.get(id(CM['xs'])) or -1) else None, excl=None if excl is None else excl.copy()))
    return mv, info
CN.body_test = body_test
_ag = CN.add_gate
def add_gate(CM, m, wm, lab, log=None):
    out, nr = _ag(CM, m, wm, lab, log)
    REC['addg'].append(dict(f=XS2F.get(id(CM['xs'])), nr=nr, a_in=int(m.sum()), a_out=int(out.sum())))
    return out, nr
CN.add_gate = add_gate
_cs = CN.carried_static
def carried_static(CM, m, lab, log=None, dbg=False):
    L = []
    def lg(s):
        L.append(s)
        if log and not (s.startswith('W1 zone') or s.startswith('W1 no object') or s.startswith('W1 not')): log(s)
    out, nr, rz = _cs(CM, m, lab, log=lg, dbg=True)
    # dbg only adds log lines; result identical. Forward only the non-dbg lines to the caller's log (keep stored logs identical)
    REC['w1'].append(dict(f=XS2F.get(id(CM['xs'])), nr=nr, a_in=int(m.sum()), log=L, rz=None if rz is None else rz.copy()))
    return out, nr, rz
CN.carried_static = carried_static
_c50 = R9.carry50
def carry50(clip, f, g, body_f, lab_g, edge_g):
    snap, wm, info = _c50(clip, f, g, body_f, lab_g, edge_g)
    REC['carry'].append(dict(f=f, g=g, a_prev=int(body_f.sum()), a_snap=int(snap.sum()), a_wm=int(wm.sum()), info=info,
                             snap=snap.copy() if heavy(g) else None, wm=wm.copy() if heavy(g) else None))
    return snap, wm, info
R9.carry50 = carry50

# ---------------- run
clip = M.Clip(tag); setK(tag)
S = TR.seg(tag)
for f in range(A, B + 1):
    if heavy(f):
        tm = LK.truth_half(S, clip.Z, f, R4)
        ROI[f] = np.ones((M.H, M.W), bool)   # full frame in the heavy window
cd = f'{DG}/cache_{tag}'; shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd)
t0 = time.time(); logs = []
res, Bd = SG0.run(clip, list(range(A, B + 1)), cd, log=lambda s: logs.append(s), store=True)
print(f'run {tag} {A}-{B} {time.time() - t0:.0f} s', flush=True)
shutil.rmtree(cd, ignore_errors=True)
fr = {f: [(oi, np.packbits(o['track'][f])) for oi, o in res.items() if f in o['track'] and o['start'] <= f <= o['end']] for f in range(A, B + 1)}
ref = pickle.load(open(f'{D}/out/sets/sim/NEW/{tag}_{A}_{B}.pkl', 'rb'))
nd = 0
for f in range(A, B + 1):
    a = ref['frames'].get(f, []); b = fr[f]
    if len(a) != len(b) or any(oa != ob or not np.array_equal(pa, pb) for (oa, pa), (ob, pb) in zip(a, b)): nd += 1; print('DIFF frame', f, flush=True)
print(f'ID CHECK {tag}: {nd} differing frames of {B - A + 1}; logs equal: {logs == ref["logs"]}', flush=True)
REC['logs'] = logs; REC['idcheck'] = nd
REC['res'] = {oi: dict(start=o['start'], end=o['end'], seeds=o['seeds'], nodes=o['nodes'], info=o['info'], t_on=o['t_on'],
                       track={f: m.copy() for f, m in o['track'].items()}) for oi, o in res.items()}
REC['T'] = clip.T; REC['tspeed'] = clip.Z['tspeed']
os.makedirs(f'{DG}/out', exist_ok=True)
pickle.dump(REC, open(f'{DG}/out/{tag}.diag.pkl', 'wb'), protocol=4)
print('SAVED', f'{DG}/out/{tag}.diag.pkl', flush=True)
