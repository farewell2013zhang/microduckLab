"""t13d/pipe_check13d.py TAG [F1MAX]: vcore::pipe (vpy.PipeRs, the robot path) vs the step-by-step sidecar order on vpy objects
(Tracker + AppModel + TrustRs, as t13d/trk_live13d.py TRUST_IMPL=rs) on a tuning recording (net cache t13a/cache), same
inputs; flags from env (FIX touch, APP, TRUST, SHOLD, ACQ, SHW, TRX). Prints differing frames (state, u, v, half, info, path).
Env TIME=1: also times both (ms per frame of the tracker part) -> out/pipe_time_TAG.json."""
import sys, os, json, time, glob
VD = os.environ.get('VPY_DIR', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13d/vpy_t13d'); sys.path.insert(0, VD)
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q')
import numpy as np, cv2, vpy
import common
from common import K
tag = sys.argv[1]; f1 = int(sys.argv[2]) if len(sys.argv) > 2 else None
R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'; common.RUNS = R9
_ld = common.load; common.load = lambda t, runs=R9: _ld(t, runs)
CD = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a/cache'
FIX = os.environ.get('FIX', 'epi:mean:0.1:touch=0.03'); fa = FIX.split(':'); TOUCH = float(fa[3][6:].rstrip('b')) if len(fa) > 3 else None; BORDER = len(fa) > 3 and fa[3].endswith('b')
APPS = os.environ.get('APP', 'llr:0.5:0.1:3:c'); TRS = os.environ.get('TRUST', '0'); SHS = os.environ.get('SHOLD', '0'); ACQS = os.environ.get('ACQ', '0')
SHW = os.environ.get('SHW', '0'); TRX = os.environ.get('TRX', '0'); TIME = os.environ.get('TIME') == '1'
vpy.set_threads(1); cv2.setNumThreads(1)
KD = (float(K[0, 0]), float(K[0, 2]), float(K[1, 2]))
trk = vpy.Tracker(np.ascontiguousarray(K)); APP = vpy.AppModel(APPS) if APPS != '0' else None
TR = vpy.TrustRs(TRS, SHS, ACQS, APPS, SHW, TRX, KD) if (TRS != '0' or SHS != '0' or ACQS != '0') else None
P = vpy.PipeRs(np.ascontiguousarray(K), TOUCH, BORDER, APPS, TRS, SHS, ACQS, SHW, TRX)
dq8 = lambda a: (a.astype(np.float32) / np.float32(255.0)).astype(np.float32)
cf = sorted(glob.glob(f'{CD}/{tag}.c*.npz')); ci = 0; cl = None; cp = 0
def cget():
    global cl, cp, ci
    if cl is None or cp >= int(cl['n']):
        z = np.load(cf[ci]); ci += 1; cp = 0; cl = {k: z[k] for k in z.files}
    j = cp; cp += 1; g = lambda k: cl[f'{k}_{j}']
    m = np.unpackbits(g('mask'))[:int(np.prod(g('shape')))].reshape(tuple(g('shape'))).astype(np.uint8)
    lt = np.zeros(m.shape, np.float32); lt[m > 0] = dq8(g('lv'))
    return int(g('i')), {'mask': m, 'light': lt, 'q_lo': dq8(g('q_lo')), 'light_lo': dq8(g('light_lo'))}, g('scs').astype(np.float32)
prev = None; nn = 0; diffs = 0; n = 0; was_a = False; ppath = ''; TA = []; TB = []
for fr in common.frames(tag, 0, f1):
    i = fr['i']; rgb = np.ascontiguousarray(cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB))
    no = scs = None
    if prev is not None and nn % 2 == 0:
        ci_, no, scs = cget(); assert ci_ == i
    nn += 1
    Hm = np.ascontiguousarray(K @ (fr['rel'] + np.outer(fr['stp'], fr['normal']) / max(fr['height'], 1e-6)) @ np.linalg.inv(K))
    up = (float(-fr['normal'][0]), float(-fr['normal'][1]))
    # A: step by step
    t0 = time.perf_counter()
    na = None
    if no is not None:
        mm, _, _ = trk.epi_gate(np.ascontiguousarray(no['mask'], np.uint8), scs, 0.1, TOUCH, BORDER) if TOUCH is not None else trk.epi_gate(np.ascontiguousarray(no['mask'], np.uint8), scs, 0.1)
        na = dict(no); na['mask'] = mm
        if APP is not None and trk.tracking:
            mm, _, _ = APP.gate(na['mask'], rgb, trk.object_mask, Hm, float(trk.half), trk.vel); na['mask'] = mm
    if TR is not None:
        TR.set_pose(np.ascontiguousarray(fr['Rc'], np.float64), tuple(float(x) for x in fr['C']))
        TR.pre(trk, None if na is None else na['mask'], scs if na is not None else None, rgb, Hm)
    st, u, v, sc, half = trk.update(rgb, Hm, up, na)
    info = []
    if TR is not None:
        st, u, v, half, info = TR.post(trk, st, u, v, half, None if na is None else na['mask'], scs if na is not None else None, rgb, APP)
    track = st == 'track'
    if APP is not None and na is not None:
        nl = track and (not was_a or trk.lock_path != ppath)
        if TR is not None and track and not TR.learn_ok(): 
            if nl: APP.learn(rgb, None, False, False)
        else: APP.learn(rgb, trk.object_mask if track else None, nl, int(trk.misses) == 0)
    was_a = track; ppath = trk.lock_path if track else ''
    ta = (time.perf_counter() - t0) * 1000
    # B: pipe
    t0 = time.perf_counter()
    b = P.frame(rgb, Hm, up, no, scs if no is not None else None, (np.ascontiguousarray(fr['Rc'], np.float64), tuple(float(x) for x in fr['C'])))
    tb = (time.perf_counter() - t0) * 1000
    TA.append(ta); TB.append(tb)
    a = (st, u, v, half, [x for x in info] if (track or (info and len(info) > 3)) else [], trk.lock_path if track else '')
    bb = (b[0], b[1], b[2], b[4], b[5] if (b[0] == 'track' or len(b[5]) > 3) else [], P.lock_path if b[0] == 'track' else '')
    if a[:4] != bb[:4] or a[5] != bb[5] or (TR is not None and track and list(a[4][:3]) != list(bb[4][:3])):
        diffs += 1
        if diffs <= 5: print('DIFF', i, a, bb)
    n += 1; prev = rgb
print(tag, 'frames', n, 'diffs', diffs, f'ms/frame step {np.median(TA):.2f} pipe {np.median(TB):.2f}')
if TIME: json.dump({'step': TA, 'pipe': TB}, open(f'out/pipe_time_{tag}.json', 'w'))
