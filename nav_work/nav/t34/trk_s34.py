"""t34/trk_s34.py = t31b/trk_s31b.py + T34 static-object memory (SMEM; off = c3m3), + long34 sim domain (sim34), OUTD default t34/out."""
"""t31b/trk_s31b.py = t31/trk_s31.py with t30/trust30 (NUD), OUTD default t31b/out, ToF never loaded (sim has no ToF: TOFV/NUQT not usable; NUQ works without ToF as T30NOTOF).
t31/trk_s31.py = t29/trk_r29.py on vision-sim sequences (t31/sim31.py): argv SEQ SUF; env SIMSTEP=E|S (exact / sensor-model step); K per sequence; no REALSTEP/MSF/ToF. Out OUTD/<SEQ with / -> __>_<E|S>.trk_SUF.jsonl.
t29/trk_r29.py = t28/trk_r28.py with t29/trust29 (T29 NUQ / TOFV / T29LOG; all off = c3m3), OUTD default t29/out; ToF cells from t29/tof29."""
"""t28/trk_r28.py = t27/trk_r27.py with t28/trust28 (T28 CHLOG + chain-force variants; all off = c3m3 with MEARN/MFAIL/MUNK set), OUTD default t28/out."""
"""t27/trk_r27.py = t26b/trk_r26b.py with t27/trust27 (T27 MEMLOG + memory-relock variants; all off = c3r), OUTD default t27/out."""
"""t26b/trk_r26b.py = t25/trk_r25.py + T26 MSF (default off = trk_r25 = c3r with FUSE/GATE off): camera step checked from the
picture with past-mover regions left out (t26b/msf26.py). MSF=sf (T15 stepfix, SF_MAXDEG) | pc | tile; MSF_MASK=1 (exclusion = previous raw
net mask + lock object mask, or SHOLD memory mask when no lock, carried by the sensors' step, dilated MSF_DIL net px); MSF_CAP deg per round.
Logs per frame (truth turn, step error before/after vs the truth step, correction, status, mask share, ms) to OUTD/TAG.sf_SUF.npz.

t25/trk_r25.py = t24/trk_r24.py + T25 GATE: the form-b output prior (FUSE, t24/prior_rt24.py unchanged) only where the target is believed to be.
GATE=0 (default) = no restriction = trk_r24 exactly.  GATE=g1|g2|g3, GDIL=px (net px, default 2):
  the gate is built at the END of frame i-1 from the tracker state (no circularity), at net size (160x90, max-pool of the full mask,
  dilated GDIL net px = ~4*GDIL full px), and carried into frame i by the same net-size floor homography step as the prior:
  g1: the current tracker lock's object mask while the lock is trusted (c3 TRUST);
  g2: g1 + SHOLD's remembered trusted target mask (TR.mem, carried by the camera) while no lock exists;
  g3: g2 but untrusted locks count too.
  prior P -> P * gate (outside: no prior; the stored next prior is still the fused p1). FUSE=0: the net ignores the prior (= c3r)."""
"""t24/trk_r23.py = t22/trk_r22.py + T23 prior nets (t24/prior_rt.py): on the cache-miss path the net gets the previous net frame's
calibrated p(moving) carried by the composed net-size floor homographies (REALSTEP steps when set); plain nets unchanged. OUTD default t24/out."""
"""t22/trk_r22.py = t19/trk_r19b.py + NET env (default Be7f) for the net cache-miss path; OUTD default t22/out."""
"""t19/trk_r19b.py = trk_r19.py + EPI_REFL=x (T19 epi floor-reflection allowance, vpy_t19 set_epi_refl; unset = off = trk_r19)
+ TRG=deg (T19 turn gate: when the camera turned more than deg per frame in the last 2 frames, trust/ACQ/ban see no epi score
  = "cannot tell": no strong credit, no measurable frame; unset = off; TRGM=post: only in TR.post (trust), not TR.pre (ACQ chain, ban); TRGM=pre: only in TR.pre)."""
"""t19/trk_r19.py = t18/trk_r17.py + REALSTEP=real|truth (port of t15/trk_r15.py: camera step/floor from t19/res/rs_TAG.npz; default off = logged step) + OUTD default t19/out. Imports trust18 from t18 by path.
t17/trk_r17.py = t16/trk_r16.py with t17/trust17 (T17 CHW/MPC/HSE/CONF, FEAT17=1 log out/TAG.f17_SUF.jsonl; CONF -> row st observe).
t13d/trk_r13d.py = t13a/trk_r13.py + T13d flags SHW / TRX (trust13d), camera pose to the module, row field 'x' (T13d event counts).
t13a/trk_r13.py TAG RUNS SUF: design 055 T13a offline replay = t12/trk_r12.py (ORACLE none) + net cache + T13a flags.
Net cache (env NETCACHE=dir, default t13a/cache): per recording, the raw net output BEFORE the F1 epi gate (mask, light on
the mask pixels, q_lo, light_lo) and the epi score map scs, in chunks of 256 net frames; computed (and written) when missing,
read otherwise (the net, epi and torch are then not run). q_lo / light_lo / light stored as 8 bit, scs float16 (disk);
the miss path uses the same rounded values, so rows with and without a cache hit are identical (not bit-identical to T12).
T13a flags (default off -> rows as trk_r12 ORACLE=none, plus logging fields):
  TRUST=...   t13a/trust13.py: a new lock earns trust from multi-frame motion evidence (epi on its blob, independent
              motion); untrusted locks: no appearance learning, shorter life without evidence.
  SHOLD=...   t13a/trust13.py: remembered target re-acquire (stopped target).
  ACQ=...     t13a/trust13.py: gap-tolerant candidate chain (needs a vpy build with set_force, VPY_DIR=t13a/vpy_t13a).
Rows: as trk_r12 + 'ep' (epi mean on the target's net blob / object mask), 'cd' (net blobs: u, v, speed, hits, travel,
area, epi mean, light, measured), 'dr' (drop reason this frame), 'tr' (trust state)."""
import sys, os, json, time, glob
VD = os.environ.get('VPY_DIR', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/vpy_t9')
sys.path.insert(0, VD)
for p in ('t7q', 't7g'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/' + p)
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7s')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13d'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t18')
import numpy as np, cv2
import vpy
assert vpy.__file__.startswith(VD), vpy.__file__
from collections import deque
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31')
import sim31
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'); import sim34  # noqa (adds the long34 domain to sim31)
SEQ = sys.argv[1]; SETTING = os.environ.get('SIMSTEP', 'E'); assert SETTING in ('E', 'S')
K = sim31.K(SEQ)
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t11')
import app_g
sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t27"); sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t28")
sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t29"); sys.path.insert(0, "/Users/samsung-pc/MicroduckLab/nav_work/nav/t30")
import trust30 as trust13, tof29
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'); import smem34
tof29.CACHE = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/cache_tof'
APPS = os.environ.get('APP', '0'); APPI = os.environ.get('APP_IMPL', 'py')
if APPS == '0': APP = None
elif APPI == 'py': APP = app_g.App(APPS)
else: APP = vpy.AppModel(APPS)
TRS = os.environ.get('TRUST', '0'); SHS = os.environ.get('SHOLD', '0'); ACQS = os.environ.get('ACQ', '0')
TRI = os.environ.get('TRUST_IMPL', 'py'); SHW = os.environ.get('SHW', '0'); TRX = os.environ.get('TRX', '0')


class TrustRsAdapter:
    """vpy.TrustRs (vcore/src/trust.rs) behind the trust13.Trust call shape"""
    def __init__(self):
        self.r = vpy.TrustRs(TRS, SHS, ACQS, APPS, SHW, TRX, (float(K[0, 0]), float(K[0, 2]), float(K[1, 2])))
        self.xlog = None

    def set_pose(self, Rc, C):
        self.r.set_pose(np.ascontiguousarray(Rc, np.float64), (float(C[0]), float(C[1]), float(C[2])))

    def pre(self, trk, no, scs, rgb, Hm, fr):
        self.r.pre(trk, None if no is None else np.ascontiguousarray(no['mask'], np.uint8), None if scs is None else np.ascontiguousarray(scs, np.float32), np.ascontiguousarray(rgb), np.ascontiguousarray(Hm, np.float64))
        return no

    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        st, u, v, half, info = self.r.post(trk, st, u, v, half, None if no is None else np.ascontiguousarray(no['mask'], np.uint8), None if scs is None else np.ascontiguousarray(scs, np.float32), np.ascontiguousarray(rgb), APP if APPI == 'rs' else None)
        if st == 'track' and info[-1] == 'hold': u, v = float(u), float(v)
        if self.xlog is not None:
            for e in self.r.events(): self.xlog[e] = self.xlog.get(e, 0) + 1
        return st, u, v, half, [int(x) if x.isdigit() else x for x in info] if (st == 'track' or len(info) > 3 or info[0] != '0' or True) else None

    def learn_ok(self, trk):
        return self.r.learn_ok()


if TRS != '0' or SHS != '0' or ACQS != '0':
    TR = trust13.Trust(TRS, SHS, ACQS, APP, APPS, SHW, TRX, (float(K[0, 0]), float(K[0, 2]), float(K[1, 2]))) if TRI == 'py' else TrustRsAdapter()
else:
    TR = None
warp = lambda m, Hh: vpy.warp_nearest(m, Hh, 360, 640)
prev_path = ''; app_info = None; app_learn = None
cv2.setNumThreads(1)
vpy.set_threads(int(os.environ.get('VPY_THREADS', '1')))
if os.environ.get('EPI_REFL'): vpy.set_epi_refl(float(os.environ['EPI_REFL'])); print('EPI_REFL', os.environ['EPI_REFL'], flush=True)
NW, NH = 90, 160
tag, RUNSD, suf = SEQ.replace('/', '__') + '_' + SETTING, None, sys.argv[2]
f0 = int(os.environ.get('F0', '0')); f1 = int(os.environ['F1MAX']) if 'F1MAX' in os.environ else None
frames = lambda t, f0=0, f1=None: sim31.frames(SEQ, SETTING, f0, f1)
FIXS = os.environ.get('FIX', 'epi:mean:0.1'); _fa = FIXS.split(':')
TOUCH = float(_fa[3][6:].rstrip('b')) if len(_fa) > 3 else None; BORDER = len(_fa) > 3 and _fa[3].endswith('b')
assert _fa[:3] == ['epi', 'mean', '0.1'], FIXS
CD = os.environ.get('NETCACHE', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t31/cache')
CH_N = 256
cfiles = sorted(glob.glob(f'{CD}/{tag}.c*.npz'))
HAVE = len(cfiles) > 0 and os.path.exists(f'{CD}/{tag}.done')
net = None
if not HAVE:
    import torch
    import epi_cue as EC
    from motion_net import Runner
    import fast_s
    torch.set_num_threads(1)
    CH = [None]
    EC.epi_channels = lambda *a, **k: CH[0]
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t24'); import prior_rt24 as PR, prior23 as P23
    net = PR.load_runner(os.environ.get('NET', 'Be7f')); assert net.epi; PS = PR.PriorState(); print('prior net', PR.is_prior(net), flush=True)
    HFs, HS, HL = deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1)
    for f in cfiles: os.remove(f)
print('vpy', vpy.__file__, 'cache', HAVE, 'TRUST', TRS, 'SHOLD', SHS, 'ACQ', ACQS, flush=True)
trk = vpy.Tracker(np.ascontiguousarray(K))
Kn = K.astype(float).copy(); Kn[:2] *= NW / 360.0
OD = os.environ.get('OUTD', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34/out')
RSM = os.environ.get('REALSTEP')   # T19 (from T15): 'real' / 'truth' (default off: the logged step)
RS = None
if RSM:
    assert RSM in ('real', 'truth'), RSM
    _z = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/res/rs_{tag}.npz'); RS = (_z['Rr_cv'], _z['Cr']) if RSM == 'real' else (_z['Rt_cv'], _z['Ct'])
out = open(f'{OD}/{tag}.trk_{suf}.jsonl', 'w')
if TR is not None and os.environ.get('MEMLOG') == '1': TR.open_memlog(f'{OD}/{tag}.mem_{suf}.jsonl')
if TR is not None: TR.tag = tag   # T28 (LORO weights)
if False and TR is not None and hasattr(TR, 'Tf') and (os.environ.get('T29LOG') == '1' or os.environ.get('NUQ', '0') != '0' or os.environ.get('TOFV', '0') != '0'):
    TR.Tf = tof29.rec(tag); TR.K29 = K   # T29 ToF cells of this recording
if TR is not None and os.environ.get('T29LOG') == '1': TR.open_t29(f'{OD}/{tag}.t29_{suf}.jsonl')
if TR is not None and os.environ.get('CHLOG') == '1': TR.open_chlog(f'{OD}/{tag}.ch_{suf}.jsonl')   # T28
if TR is not None and (os.environ.get('FEAT') == '1' or os.environ.get('FEAT17') == '1') and hasattr(TR, 'open_log'): TR.open_log(f'{OD}/{tag}.feat_{suf}.jsonl')
SM = smem34.StaticMem(K, TR) if os.environ.get('SMEM', '0') != '0' else None   # T34
if SM is not None and SM.tof and TR is not None: TR.Tf = tof29.rec(tag); TR.K29 = K
if SM is not None and os.environ.get('SMLOG', '1') == '1': SM.open_log(f'{OD}/{tag}.sm_{suf}.jsonl')
lock_id = 0; was_track = False; was_track_a = False
TD = None   # T39 TURNDEF=HI:LO (t39/turndef39.py), default off
if os.environ.get('TURNDEF'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t39'); import turndef39; TD = turndef39.TurnDefer(os.environ['TURNDEF'])
f64 = lambda a: np.ascontiguousarray(a, np.float64)
prev = None; nn = 0; floor_prev = None
# cache state
cbuf = []; cidx = 0; cload = None; cpos = 0


q8 = lambda a: np.clip(np.rint(np.asarray(a, np.float32) * 255.0), 0, 255).astype(np.uint8)
dq8 = lambda a: (a.astype(np.float32) / np.float32(255.0)).astype(np.float32)


def dq8_full(light, m8):
    lt = np.zeros(m8.shape, np.float32); lt[m8 > 0] = dq8(q8(np.asarray(light, np.float32)[m8 > 0])); return lt


def cache_put(rec):
    global cbuf, cidx
    cbuf.append(rec)
    if len(cbuf) == CH_N: cache_flush()


def cache_flush():
    global cbuf, cidx
    if not cbuf: return
    d = {}
    for j, r in enumerate(cbuf):
        for k, v in r.items(): d[f'{k}_{j}'] = v
    d['n'] = np.array(len(cbuf))
    np.savez_compressed(f'{CD}/{tag}.c{cidx:03d}.npz', **d); cidx += 1; cbuf = []


def cache_get():
    global cload, cpos, cidx
    if cload is None or cpos >= int(cload['n']):
        cload = np.load(f'{CD}/{tag}.c{cidx:03d}.npz'); cidx += 1; cpos = 0
        cload = {k: cload[k] for k in cload.files}
    j = cpos; cpos += 1
    g = lambda k: cload[f'{k}_{j}']
    m = np.unpackbits(g('mask'))[:int(np.prod(g('shape')))].reshape(tuple(g('shape'))).astype(np.uint8)
    lt = np.zeros(m.shape, np.float32); lt[m > 0] = dq8(g('lv'))
    return int(g('i')), {'mask': m, 'light': lt, 'q_lo': dq8(g('q_lo')), 'light_lo': dq8(g('light_lo'))}, g('scs').astype(np.float32)


GATE = os.environ.get('GATE', '0'); GDIL = int(os.environ.get('GDIL', '2')); GS = None; gstat = {'nf': 0, 'lock': 0, 'mem': 0, 'none': 0, 'px': 0}
GK = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GDIL + 1, 2 * GDIL + 1)) if GDIL > 0 else None


def gate_prior(Pp, hst):
    if GATE == '0': return Pp
    gstat['nf'] += 1
    if GS is None or hst is None: gstat['none'] += 1; return np.zeros_like(Pp)
    g = (P23.warp(GS[0], hst) > 0.5).astype(np.float32); gstat[GS[1]] += 1; gstat['px'] += int(g.sum())
    return Pp * g


def gate_build():
    """end of a frame: (net-size float32 gate, kind) from the tracker state, or None."""
    if GATE == '0' or TR is None: return None
    real = bool(TR.prev_track); om = trk.object_mask if real else None
    m = None; kind = None
    if real and om is not None and (TR.trusted or GATE == 'g3'): m = om; kind = 'lock'
    elif (not real) and GATE in ('g2', 'g3') and TR.mem is not None: m = TR.mem['mask']; kind = 'mem'
    if m is None: return None
    m = np.asarray(m) > 0
    if not m.any(): return None
    g = (cv2.resize(m.astype(np.uint8) * 255, (NW, NH), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    if GK is not None: g = cv2.dilate(g, GK)
    return (g.astype(np.float32), kind)


MSF = os.environ.get('MSF') or None   # T26
if MSF is not None:
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t26b'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23')
    import msf26b as MS, prior23 as P23m
    SF = MS.SF; MSK = os.environ.get('MSF_MASK', '0') == '1'; MCAP = float(os.environ.get('MSF_CAP', '0.6')); MDIL = int(os.environ.get('MSF_DIL', '3')); MW = float(os.environ.get('MSF_W', '1'))
    MKER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MDIL + 1, 2 * MDIL + 1)) if MDIL > 0 else None
    RT = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/res/rs_{tag}.npz')['Rt_cv']
    EXB = None; sfg_prev = None; SFLOGA = []; nraw = None
    _ang = lambda A: float(np.degrees(np.arccos(np.clip((np.trace(A) - 1) / 2, -1, 1))))
    tonet = lambda m: (cv2.resize((np.asarray(m) > 0).astype(np.uint8) * 255, (NW, NH), interpolation=cv2.INTER_AREA) > 0)
    SPLIT = os.environ.get('MSF_SPLIT', '0') == '1'; WT = MS.WTable(os.environ['MSF_WT']) if os.environ.get('MSF_WT') else None   # T26b V1 / V2
    MBOX = float(os.environ.get('MSF_BOX', '-1')); MBIG = float(os.environ.get('MSF_BIG', '0.02')); MTEX = float(os.environ.get('MSF_TEX', '0'))   # T26b V3
    EXL = None; SFLOGB = []
    print('T26b SPLIT', SPLIT, 'WT', os.environ.get('MSF_WT'), 'BOX', MBOX, 'BIG', MBIG, 'TEX', MTEX, flush=True)
    print('MSF', MSF, 'mask', MSK, 'cap', MCAP, 'dil', MDIL, 'SF_MAXDEG', SF.MAXDEG, flush=True)
TRG = float(os.environ['TRG']) if os.environ.get('TRG') else None; _rots = [0.0, 0.0]; n_trg = 0
prev_drops = {}
BS = None   # T40 BSCORE=MODEL:THR[:A] | log (t40/bscore40.py): unified lock-birth score, output only; default off
if os.environ.get('BSCORE'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t40'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29'); import bscore40
    BS = bscore40.from_env(os.environ, K, None, tag)
EMO = None   # T43 EMO=log | gate spec (t43/emo43.py, t43/gate43.py): colour-edge motion evidence for locks; default off
if os.environ.get('EMO'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43'); import emo43
    EMO = emo43.EMO(os.environ['EMO'], K, tag)
for fr in frames(tag, f0, f1):
    i = fr['i']; T = {}
    bs_raw = None
    rgb = cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB)
    if RS is not None:   # T15/T19 REALSTEP: camera step + floor from res/rs_TAG.npz (truth FK, or truth FK + robot-like sensor errors)
        Rw, Cw = RS[0][i], RS[1][i]
        if not fr['gap']:
            R0, C0 = RS[0][i - 1], RS[1][i - 1]; fr['rel'] = Rw.T @ R0; fr['stp'] = Rw.T @ (C0 - Cw)
        fr['normal'] = Rw.T @ np.array([0, 0, -1.0]); fr['height'] = float(Cw[2])
    rel, stp, gap = fr['rel'], fr['stp'], fr['gap']
    tdw = TD.rate(rel, fr['sim_t'], gap) if TD is not None else None
    if SM is not None: SM.step(fr)   # T34
    if MSF is not None:   # T26: picture check of the sensors' step, past-mover regions left out
        ts0 = time.perf_counter(); rel_imu = rel
        sfg = cv2.resize(cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2GRAY), (NW, NH), interpolation=cv2.INTER_AREA).astype(np.float32)
        if EXB is not None:
            EXB = None if (gap or floor_prev is None) else P23m.warp(EXB, P23m.hom(rel_imu, stp, floor_prev[0], floor_prev[1], Kn))
        if EXL is not None:
            EXL = None if (gap or floor_prev is None) else P23m.warp(EXL, P23m.hom(rel_imu, stp, floor_prev[0], floor_prev[1], Kn))
        excl = None
        if MSK and EXB is not None:
            excl = (EXL if (MBOX >= 0 and EXL is not None) else EXB) > 0.5
            if MKER is not None: excl = cv2.dilate(excl.astype(np.uint8), MKER) > 0
        sst = 0; sfi = None; tex = -1.0; wv = 1.0
        if MTEX > 0 or os.environ.get('MSF_LOGB') == '1': tex = MS.tex_frac(sfg, excl)
        if sfg_prev is not None and not gap and floor_prev is not None and MTEX > 0 and tex < MTEX: sst = 3   # T26b V3: too little unmasked texture -> sensors
        elif sfg_prev is not None and not gap and floor_prev is not None:
            if MSF == 'sf': rel, sfi = SF.refine(sfg_prev, sfg, rel, stp, floor_prev[0], floor_prev[1], Kn); sst = 2 if sfi['n'] > 0 else 1
            else: rel, sfi = MS.refine_m(sfg_prev, sfg, rel, stp, floor_prev[0], floor_prev[1], Kn, excl, MCAP, MSF); sst = sfi['st']
            if WT is not None and sst == 2:   # T26b V2: weight by turn rate x peak confidence
                wv = WT(_ang(np.asarray(rel_imu)), sfi['r0']); rel = cv2.Rodrigues(wv * cv2.Rodrigues(np.asarray(rel) @ np.asarray(rel_imu).T)[0])[0] @ rel_imu
            if MW != 1.0 and sst == 2: rel = cv2.Rodrigues(MW * cv2.Rodrigues(np.asarray(rel) @ np.asarray(rel_imu).T)[0])[0] @ rel_imu   # MSF_W: weighted fusion with the sensors
        sfg_prev = sfg; T['sf'] = (time.perf_counter() - ts0) * 1000
        if not gap and i > 0:
            Rtr = RT[i].T @ RT[i - 1]
            if os.environ.get('MSF_LOGB') == '1':
                SFLOGB.append([i, _ang(np.asarray(rel_imu)), (sfi or {}).get('r0', -1.0), tex] + list(cv2.Rodrigues(np.asarray(rel) @ np.asarray(rel_imu).T)[0][:, 0])
                              + list(cv2.Rodrigues(Rtr @ np.asarray(rel_imu).T)[0][:, 0]) + [sst, 0.0 if excl is None else float(excl.mean()), wv])
            SFLOGA.append((i, _ang(Rtr), _ang(rel_imu.T @ Rtr), _ang(np.asarray(rel).T @ Rtr), _ang(np.asarray(rel) @ np.asarray(rel_imu).T), sst, 0.0 if excl is None else float(excl.mean()), T['sf']))
    if TRG is not None:
        _rots = [_rots[1], 0.0 if gap else float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))))]
    if not HAVE:
        small = cv2.resize(rgb, (NW, NH), interpolation=cv2.INTER_AREA)
        HFs.append(small); HS.append(None if gap else (rel, stp)); HL.append((fr['normal'], fr['height']))
        hst = None if (gap or floor_prev is None) else P23.hom(rel, stp, floor_prev[0], floor_prev[1], Kn)
        PS.step(hst)
    no = None; scs = None
    if prev is not None and nn % 2 == 0:
        t0 = time.perf_counter()
        if HAVE:
            ci, no, scs = cache_get(); assert ci == i, (ci, i)
        else:
            past = mid = None
            if len(HFs) >= 3 and HS[-1] is not None:
                _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(list(HFs), list(HS), list(HL))
            cv = lambda q: None if q is None else (q[0], f64(q[1]), f64(q[2]), f64(q[3]), float(q[4]))
            s, c1 = vpy.epi_score(HFs[-1], HFs[-2], f64(rel), f64(stp), f64(floor_prev[0]), float(floor_prev[1]), f64(Kn), cv(past), cv(mid))
            ep = np.stack([np.log1p(s) / 4, np.log1p(c1) / 4], -1).astype(np.float32); CH[0] = ep
            no = PR.net_call_p(net, vpy, rgb, prev, HFs[-1], HFs[-2], rel, stp, floor_prev[0], floor_prev[1], K, ep, gate_prior(PS.prior(), hst)); PS.set(no['p1'])
            scs = (np.expm1(ep[..., 0] * 4.0) * np.minimum(np.expm1(ep[..., 1] * 4.0), 1.0)).astype(np.float32)
            m8 = np.ascontiguousarray(no['mask'], np.uint8)
            cache_put({'i': np.array(i), 'shape': np.array(m8.shape), 'mask': np.packbits(m8 > 0), 'lv': q8(np.asarray(no['light'], np.float32)[m8 > 0]),
                       'q_lo': q8(no['q_lo']), 'light_lo': q8(no['light_lo']), 'scs': scs.astype(np.float16)})
            # the cache holds 8-bit q_lo / light_lo / light and float16 scs: use the same rounded values now (cache hit = miss)
            no = {'mask': no['mask'], 'light': dq8_full(no['light'], m8), 'q_lo': dq8(q8(no['q_lo'])), 'light_lo': dq8(q8(no['light_lo']))}
            scs = scs.astype(np.float16).astype(np.float32)
            no = dict(no); no['mask'] = m8
        T['net'] = (time.perf_counter() - t0) * 1000
        if MSF is not None: nraw = np.asarray(no['mask']).copy()
        if TR is not None: TR.nraw_m = no['mask']   # T28: raw net mask (before the epi gate) for the frame noise unit
        _smraw = no['mask']   # T34
        bs_raw = no['mask']   # T40: raw net mask before the epi gate
        mm, _nb, _nd = (trk.epi_gate(np.ascontiguousarray(no['mask'], np.uint8), np.ascontiguousarray(scs), 0.1) if TOUCH is None else trk.epi_gate(np.ascontiguousarray(no['mask'], np.uint8), np.ascontiguousarray(scs), 0.1, TOUCH, BORDER))
        no = dict(no); no['mask'] = mm
        if SM is not None:   # T34 static-object memory
            _ts = time.perf_counter(); no, scs = SM.net(_smraw, no, scs, fr, i); T['sm'] = (time.perf_counter() - _ts) * 1000
    nn += 1
    relH = rel_imu if (MSF is not None and SPLIT) else rel   # T26b V1: tracker keeps the sensors' step
    Hm = K @ (relH + np.outer(stp, fr['normal']) / max(fr['height'], 1e-6)) @ np.linalg.inv(K)
    app_info = None; app_learn = None
    ta0 = time.perf_counter()
    if APP is not None and no is not None and trk.tracking:
        omp = trk.object_mask
        if APPI == 'py':
            mm, nj, nd = APP.gate(np.ascontiguousarray(no['mask'], np.uint8), rgb, omp, Hm, trk.half, trk.vel, warp)
        else:
            mm, nj, nd = APP.gate(np.ascontiguousarray(no['mask'], np.uint8), np.ascontiguousarray(rgb), omp, np.ascontiguousarray(Hm), float(trk.half), trk.vel)
        no = dict(no); no['mask'] = mm; app_info = [nj, nd]
    T['app'] = (time.perf_counter() - ta0) * 1000
    if EMO is not None and EMO.drop_next:   # T43: a rejected / ended lock -> the tracker drops it (a re-lock gets a new id)
        trk.force_drop('emo'); EMO.drop_next = False; was_track = False
    if TR is not None:
        t0 = time.perf_counter()
        if hasattr(TR, 'set_pose'): TR.set_pose(fr['Rc'], fr['C'])
        if hasattr(TR, 'xlog'): TR.xlog = {}
        scs_tr = scs if (TRG is None or max(_rots) <= TRG) else None
        if scs is not None and scs_tr is None: n_trg += 1
        no = TR.pre(trk, no, scs if os.environ.get('TRGM') == 'post' else scs_tr, rgb, Hm, fr)   # TRGM=post: gate only trust earn/drop, not ACQ/ban
        T['tr'] = (time.perf_counter() - t0) * 1000
    rn = None
    if no is not None:
        rn = {'mask': np.ascontiguousarray(no['mask'], np.uint8), 'light': np.ascontiguousarray(no['light'], np.float32),
              'q_lo': np.ascontiguousarray(no['q_lo'], np.float32), 'light_lo': np.ascontiguousarray(no['light_lo'], np.float32)}
    t0 = time.perf_counter()
    st, u, v, sc, half = trk.update(np.ascontiguousarray(rgb), np.ascontiguousarray(Hm), (float(-fr['normal'][0]), float(-fr['normal'][1])), rn)
    T['h'] = (time.perf_counter() - t0) * 1000
    trs = None
    if TR is not None:
        t0 = time.perf_counter()
        st, u, v, half, trs = TR.post(trk, st, u, v, half, no, scs if (TRG is None or os.environ.get('TRGM') == 'pre') else scs_tr, rgb, fr)   # TRGM=pre: gate only ACQ/ban
        T['tr'] = T.get('tr', 0) + (time.perf_counter() - t0) * 1000
    if MSF is not None and MSK:   # T26: exclusion base for the next frame (past evidence only)
        _b = tonet(nraw) if nraw is not None else (EXB > 0.5 if EXB is not None else np.zeros((NH, NW), bool)); nraw = None
        _lk = None
        if st == 'track' and trk.object_mask is not None: _lk = tonet(trk.object_mask); _b = _b | _lk
        elif TR is not None and getattr(TR, 'mem', None) is not None: _lk = tonet(TR.mem['mask']); _b = _b | _lk
        EXB = _b.astype(np.float32)
        if MBOX >= 0: EXL = MS.box_widen(_b, _lk, MBIG, MBOX).astype(np.float32)   # T26b V3 (recomputed each frame from the unwidened base)
    dr = trk.drops; dd = [k for k in dr if dr[k] != prev_drops.get(k, 0)]; prev_drops = dr
    if SM is not None: SM.end(st, trk, TR)   # T34
    if st == 'track' and not was_track: lock_id += 1
    was_track = st == 'track'
    om = trk.object_mask if st == 'track' else None
    if APP is not None and no is not None:
        nl_ = st == 'track' and (not was_track_a or trk.lock_path != prev_path)
        omL = om if (TR is None or TR.learn_ok(trk)) else None
        if omL is None and om is not None and TR is not None:
            app_learn = 'untrusted'
            if nl_ and hasattr(APP, 'reset'): APP.reset()
            elif nl_: APP.learn(np.ascontiguousarray(rgb), None, False, False)
        else:
            app_learn = APP.learn(np.ascontiguousarray(rgb), omL, nl_, int(trk.misses) == 0)
    was_track_a = st == 'track'; prev_path = trk.lock_path if st == 'track' else ''
    hbb = None
    if om is not None and om.any():
        ys, xs = np.nonzero(om); hbb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    epr = None; cdr = None
    if no is not None and scs is not None:
        m4 = np.asarray(no['mask'])[::4, ::4] > 0
        if om is not None:
            o4 = om[::4, ::4] > 0; ob = o4 & m4
            epr = [round(float(scs[ob].mean()), 3) if ob.any() else None, round(float(scs[o4].mean()), 3) if o4.any() else None, int(ob.sum()), int(o4.sum())]
        cs = trk.cands
        if cs:
            nl, lab = cv2.connectedComponents(m4.astype(np.uint8), connectivity=8)
            cdr = []
            for c in cs:
                uu, vv = c[0], c[1]
                lb = lab[min(lab.shape[0] - 1, int(vv) // 4), min(lab.shape[1] - 1, int(uu) // 4)]
                em = round(float(scs[lab == lb].mean()), 3) if lb > 0 else None
                cdr.append([round(uu, 1), round(vv, 1), round(float(np.hypot(c[2], c[3])), 2), int(c[4]), round(float(c[5]), 1), int(c[7]), em, round(float(c[8]), 2), bool(c[9])])
    if TR is not None and getattr(TR, 'obs_now', False): st = 'observe'   # T17 CONF: low-confidence lock, output only
    if TD is not None and not TD.ok(st == 'track', lock_id) and st == 'track': st = 'defer'   # T39 TURNDEF (output only)
    if BS is not None and not BS.frame(i, fr['sim_t'], fr['gap'], fr['rel'], fr['stp'], fr['normal'], fr['height'], st == 'track', lock_id, u, v, hbb, trk.lock_path, trs,
                                       int(trk.hits), bs_raw, scs if bs_raw is not None else None, fr.get('Rc'), fr.get('C')) and st == 'track': st = 'defer'   # T40 BSCORE (output only)
    if EMO is not None and not EMO.frame(i, fr['sim_t'], fr['gap'], fr['rel'], fr['stp'], fr['normal'], fr['height'], rgb, was_track, lock_id,
                                         trk.object_mask if was_track else None, hbb, u, v, fr.get('Rc')) and st == 'track': st = 'emo'   # T43 EMO
    out.write(json.dumps({'i': i, 'sim_t': fr['sim_t'], 'score': None, 'net': no is not None,
                          'st': st, 'u': u, 'v': v, 'half': half, 'misses': int(trk.misses), 'still': int(trk.still_frames), 'ntg': int(len(trk.tg_pts)), 'bb': hbb, 'path': trk.lock_path, 'id': lock_id, 'app': app_info, 'al': app_learn,
                          'ep': epr, 'cd': cdr, 'dr': dd or None, 'tr': trs, 'hits': int(trk.hits), 'x': (TR.xlog or None) if TR is not None and hasattr(TR, 'xlog') else None,
                          'T': {k: round(x, 2) for k, x in T.items()}}) + '\n')
    prev = rgb; floor_prev = (fr['normal'], fr['height'])
    if not HAVE and GATE != '0': GS = gate_build()
    if i % 2000 == 0:
        out.flush(); print(i, st, flush=True)
out.close()
if EMO is not None: print('T43 EMO', os.environ['EMO'], EMO.close(), flush=True)
if BS is not None: print('T40 BSCORE', os.environ['BSCORE'], BS.close(), flush=True)
if SM is not None: SM.close(f'{OD}/{tag}.smsum_{suf}.json'); print('N34', SM.n, flush=True)   # T34
if TR is not None and getattr(TR, 'flog', None) is not None: TR.flog.close()
if TR is not None and hasattr(TR, 'close_memlog'): TR.close_memlog(); print('N27', TR.n27, flush=True)
if TR is not None and hasattr(TR, 'close_chlog'): TR.close_chlog(); print('N28', TR.n28, flush=True)   # T28
if TR is not None and hasattr(TR, 'close_t29'): TR.close_t29(); print('N29', TR.n29, flush=True)   # T29
if GATE != '0': print('GATESTAT', GATE, GDIL, gstat, flush=True)
if TRG is not None: print('TRG net frames without trust score', n_trg, flush=True)
if TR is not None and hasattr(TR, 'n_lw'): print('LWSTAT', TR.n_lw, flush=True)
if MSF is not None:
    _A = np.array(SFLOGA); np.savez(f'{OD}/{tag}.sf_{suf}.npz', a=_A, **({'b': np.array(SFLOGB)} if SFLOGB else {}))
    f = _A[:, 1] >= 2; print('SFSTAT n %d acc %.3f | fast>=2: err imu %.3f fix %.3f (med) n %d' % (len(_A), (_A[:, 5] == 2).mean(), np.median(_A[f, 2]) if f.any() else -1, np.median(_A[f, 3]) if f.any() else -1, int(f.sum())), flush=True)
if not HAVE:
    cache_flush(); open(f'{CD}/{tag}.done', 'w').write('ok')
print('done')
