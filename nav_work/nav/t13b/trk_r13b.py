"""t12/trk_r12.py: = t11/trk_r11.py + T12a DETECTION ORACLE (env ORACLE, default none = trk_r11). Truth target mask
(t8/truth_8.truth_v, T7v registered outline) on the same net frames (every 2nd frame), same blob format (mask 0/1 full size,
light, q_lo/light_lo at net size). 'Moving' = truth speed >= 0.05 m/s (a motion net cannot see a still box); 'present' =
truth mask >= 40 px. Modes (applied after the F1 epi gate, before the APP gate, i.e. replacing the detection stage):
  full   = net not run; mask = truth target if present & moving, light 0, q_lo = truth at net size, light_lo 0
  fullst = as full but also when the target is still (present only)
  rec    = net + gate, OR truth target if present & moving (light zeroed on it, q_lo max'ed with truth)  [recall oracle]
  prec   = net + gate, mask AND dilate(truth, 5 px) (every false blob / false extension removed)        [precision oracle]
Writes t12/out. Also per row 'or' = [truth px, moving, net-mask px before oracle, net px on truth]. Old header:
t11/trk_r11.py: = t9/trk_r9.py + T11 appearance cue APP=llr:TAU[:ALPHA:KMIN] (default off; APP_IMPL=py: t11/app_g.py,
rs: vpy.AppModel). Out t11/out/TAG.trk_SUF.jsonl. Header of t9/trk_r9.py follows.
t9/trk_r9.py TAG RUNS SUF: design 055 T9 offline replay of a recording (RUNS = t8/runs or t7/runs) through h2 (Be7f +
epi gate in Rust + COAST_H env), = t7s/trk_s.py FAST_FIX=2 FAST_NET=1 with: FIX env (default epi:mean:0.1; T9 F1
'epi:mean:0.1:touch=T[b]' -> vpy epi_gate touch / border), VPY_DIR default t9/vpy_t9, rows also carry lock 'path' and 'id'.
Out t9/out/TAG.trk_SUF.jsonl. Copy of t7s/trk_s.py header follows.
t7s/trk_s.py TAG SUF [F0 F1]: design 055 T7s - the h2 net tracker alone (Be7f + FIX=epi:mean:0.1 + COAST_H h2 env from
the caller), epi in Rust, as the H stream of t7r/trk_r.py (FU_SYNC=0 FU_GATE=0). Env VPY_DIR picks the vpy build
(default t7s/vpy_t7s; t7r/vpy_t7r = the T7r baseline build). Speed-only flags are read by vcore (see RUNS.txt).
Out t7s/out/TAG.trk_aligned_H{SUF}.jsonl (row format as t7h; score with score_s.py). Timing per frame in T (ms):
epi, h (vcore update), hs (vcore stage_ms if the build has it), fix, netpre / netpost (Python CPU around the net), netall."""
import sys, os, json, time
VD = os.environ.get('VPY_DIR', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/vpy_t9')
sys.path.insert(0, VD)
for p in ('t7q', 't7g'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/' + p)
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7s')
import numpy as np, cv2
import vpy
assert vpy.__file__.startswith(VD), vpy.__file__
from collections import deque
import common
from common import K
import epi_cue as EC
import torch
from motion_net import Runner
import fix_g
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t11')
import app_g
APPS = os.environ.get('APP', '0'); APPI = os.environ.get('APP_IMPL', 'py')
if APPS == '0': APP = None
elif APPI == 'py': APP = app_g.App(APPS)
else: APP = vpy.AppModel(APPS)
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8')
from truth_8 import truth_v
ORA = os.environ.get('ORACLE', 'none'); assert ORA in ('none', 'full', 'fullst', 'rec', 'prec'), ORA
TZ = None
warp = lambda m, Hh: vpy.warp_nearest(m, Hh, 360, 640)
prev_path = ''; app_info = None; app_learn = None
torch.set_num_threads(1); cv2.setNumThreads(1)
vpy.set_threads(int(os.environ.get('VPY_THREADS', '1')))
NW, NH = 90, 160
tag, RUNSD, suf = sys.argv[1], sys.argv[2], sys.argv[3]
f0 = 0; f1 = int(os.environ['F1MAX']) if 'F1MAX' in os.environ else None
common.RUNS = RUNSD
if ORA != 'none': TZ = np.load(f'{RUNSD}/{tag}.truth.npz'); TZ = {k: TZ[k] for k in TZ.files}
DIL = np.ones((11, 11), np.uint8)
_ld = common.load; common.load = lambda t, runs=RUNSD: _ld(t, runs)
frames = common.frames
FIXS = os.environ.get('FIX', 'epi:mean:0.1'); _fa = FIXS.split(':')
TOUCH = float(_fa[3][6:].rstrip('b')) if len(_fa) > 3 else None; BORDER = len(_fa) > 3 and _fa[3].endswith('b')
assert _fa[:3] == ['epi', 'mean', '0.1'], FIXS
print('vpy', vpy.__file__, 'COAST_H', os.environ.get('COAST_H'), flush=True)
CH = [None]
EC.epi_channels = lambda *a, **k: CH[0]
net = Runner(os.environ.get('NET', 'Be7f')); assert net.epi   # T13b: NET env
import fast_s
FAST_FIX = int(os.environ.get("FAST_FIX", "2")); FAST_NET = int(os.environ.get('FAST_NET', '1'))
FX = fix_g.Fix(FIXS)
assert FAST_FIX in (0, 2)
print('FAST_FIX', FAST_FIX, 'FAST_NET', FAST_NET, 'FIX', FIXS, TOUCH, BORDER, flush=True)
trk = vpy.Tracker(np.ascontiguousarray(K))
Kn = K.astype(float).copy(); Kn[:2] *= NW / 360.0
OD = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13b/out'
out = open(f'{OD}/{tag}.trk_{suf}.jsonl', 'w')
lock_id = 0; was_track = False; was_track_a = False
HFs, HS, HL = deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1)
f64 = lambda a: np.ascontiguousarray(a, np.float64)
prev = None; nn = 0; floor_prev = None
for fr in frames(tag, f0, f1):
    i = fr['i']; T = {}; Tc = {}; tc = time.thread_time
    rgb = cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter()
    small = cv2.resize(rgb, (NW, NH), interpolation=cv2.INTER_AREA)
    T['small'] = (time.perf_counter() - t0) * 1000
    rel, stp, gap = fr['rel'], fr['stp'], fr['gap']
    HFs.append(small); HS.append(None if gap else (rel, stp)); HL.append((fr['normal'], fr['height']))
    no = None
    orow = None
    if prev is not None and nn % 2 == 0 and ORA in ('full', 'fullst'):
        tm = truth_v(fr['bgr'], TZ, i)[0]; pres = tm.sum() >= 40; mv = bool(TZ['speed'][i] >= 0.05)
        if not (pres and (mv or ORA == 'fullst')): tm = np.zeros_like(tm)
        tm8 = tm.astype(np.uint8)
        no = {'mask': tm8, 'light': np.zeros(tm.shape, np.float32), 'q_lo': cv2.resize(tm8.astype(np.float32), (NW, NH), interpolation=cv2.INTER_AREA), 'light_lo': np.zeros((NH, NW), np.float32)}
        orow = [int(tm.sum()), mv, 0, 0]
    elif prev is not None and nn % 2 == 0:
        t0 = time.perf_counter(); c0 = tc()
        past = mid = None
        if len(HFs) >= 3 and HS[-1] is not None:
            _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(list(HFs), list(HS), list(HL))
        cv = lambda q: None if q is None else (q[0], f64(q[1]), f64(q[2]), f64(q[3]), float(q[4]))
        s, c1 = vpy.epi_score(HFs[-1], HFs[-2], f64(rel), f64(stp), f64(floor_prev[0]), float(floor_prev[1]), f64(Kn), cv(past), cv(mid))
        T['epi'] = (time.perf_counter() - t0) * 1000; Tc['epi'] = (tc() - c0) * 1000
        ep = np.stack([np.log1p(s) / 4, np.log1p(c1) / 4], -1).astype(np.float32); CH[0] = ep
        t0 = time.perf_counter()
        if FAST_NET:
            no = fast_s.net_call(net, vpy, rgb, prev, HFs[-1], HFs[-2], rel, stp, floor_prev[0], floor_prev[1], K, ep)
        else:
            no = net(rgb, prev, rel, stp, floor_prev[0], floor_prev[1], K, None, None)
        T['netall'] = (time.perf_counter() - t0) * 1000
        T['netpre'] = 1000 * net.timing['pre'][-1]; T['netpost'] = 1000 * net.timing['post'][-1]
        t0 = time.perf_counter(); c0 = tc()
        if FAST_FIX == 2:   # the gate in Rust (vcore fixgate), same decisions
            scs = (np.expm1(ep[..., 0] * 4.0) * np.minimum(np.expm1(ep[..., 1] * 4.0), 1.0)).astype(np.float32)
            mm, _nb, _nd = (trk.epi_gate(np.ascontiguousarray(no['mask'], np.uint8), np.ascontiguousarray(scs), 0.1) if TOUCH is None else trk.epi_gate(np.ascontiguousarray(no['mask'], np.uint8), np.ascontiguousarray(scs), 0.1, TOUCH, BORDER))
            no = dict(no); no['mask'] = mm
        else:
            no = FX(no, ep, trk)
        T['fix'] = (time.perf_counter() - t0) * 1000; Tc['fix'] = (tc() - c0) * 1000
        if ORA in ('rec', 'prec'):
            tm = truth_v(fr['bgr'], TZ, i)[0]; pres = tm.sum() >= 40; mv = bool(TZ['speed'][i] >= 0.05)
            nm = np.asarray(no['mask']).astype(bool); orow = [int(tm.sum()), mv, int(nm.sum()), int((nm & tm).sum())]
            no = dict(no)
            if ORA == 'rec' and pres and mv:
                no['mask'] = (nm | tm).astype(np.uint8); lt = np.array(no['light'], np.float32); lt[tm] = 0; no['light'] = lt
                no['q_lo'] = np.maximum(np.asarray(no['q_lo'], np.float32), cv2.resize(tm.astype(np.float32), (NW, NH), interpolation=cv2.INTER_AREA))
            elif ORA == 'prec':
                no['mask'] = (nm & cv2.dilate(tm.astype(np.uint8), DIL).astype(bool)).astype(np.uint8)
    nn += 1
    Hm = K @ (rel + np.outer(stp, fr['normal']) / max(fr['height'], 1e-6)) @ np.linalg.inv(K)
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
    rn = None
    if no is not None:
        rn = {'mask': np.ascontiguousarray(no['mask'], np.uint8), 'light': np.ascontiguousarray(no['light'], np.float32),
              'q_lo': np.ascontiguousarray(no['q_lo'], np.float32), 'light_lo': np.ascontiguousarray(no['light_lo'], np.float32)}
    t0 = time.perf_counter(); c0 = tc()
    st, u, v, sc, half = trk.update(np.ascontiguousarray(rgb), np.ascontiguousarray(Hm), (float(-fr['normal'][0]), float(-fr['normal'][1])), rn)
    T['h'] = (time.perf_counter() - t0) * 1000; Tc['h'] = (tc() - c0) * 1000
    if hasattr(trk, 'stage_ms'): T['hs'] = [round(x, 2) for x in trk.stage_ms]
    if st == 'track' and not was_track: lock_id += 1
    was_track = st == 'track'
    om = trk.object_mask if st == 'track' else None
    if APP is not None and no is not None:
        nl_ = st == 'track' and (not was_track_a or trk.lock_path != prev_path)
        ta0 = time.perf_counter()
        app_learn = APP.learn(np.ascontiguousarray(rgb), om, nl_, int(trk.misses) == 0) if APPI == 'py' else APP.learn(np.ascontiguousarray(rgb), om, nl_, int(trk.misses) == 0)
        T['app'] += (time.perf_counter() - ta0) * 1000
    was_track_a = st == 'track'; prev_path = trk.lock_path if st == 'track' else ''
    hbb = None
    if om is not None and om.any():
        ys, xs = np.nonzero(om); hbb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    rs = T.get('epi', 0) + T['h'] + T.get('fix', 0) + T.get('netpre', 0) + T.get('netpost', 0)
    out.write(json.dumps({'i': i, 'sim_t': fr['sim_t'], 'score': None, 'net': no is not None, 'rs_ms': round(rs, 2), 'net_ms': round(T.get('netall', 0), 2),
                          'st': st, 'u': u, 'v': v, 'half': half, 'misses': int(trk.misses), 'still': int(trk.still_frames), 'ntg': int(len(trk.tg_pts)), 'bb': hbb, 'path': trk.lock_path, 'id': lock_id, 'or': orow, 'app': app_info, 'al': app_learn, 'ai': getattr(APP, 'last', None) if (APPI == 'py' and app_info is not None) else None,
                          'T': {k: (round(x, 2) if not isinstance(x, list) else x) for k, x in T.items()}, 'Tc': {k: round(x, 2) for k, x in Tc.items()}}) + '\n')
    prev = rgb; floor_prev = (fr['normal'], fr['height'])
    if i % 1000 == 0:
        out.flush(); print(i, st, flush=True)
out.close()
print('done')
