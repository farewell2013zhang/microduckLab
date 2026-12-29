"""t7r/trk_r.py TAG SUF [F0 F1]: design 055 T7r offline - the fusion tracker FU (t7r/fu.py) on a recorded twin run.
Per frame (frames, poses, K as t7h/trk_h.py MODE aligned via t7q/common.frames):
  net frames (every 2nd): the epi cue once in Rust (vpy.epi_score at the net's size, history as epi_cue.history_pairs) ->
  Be7f input channels (epi_cue.epi_channels replaced by the precomputed ones), the T7g gate FIX=epi:mean:0.1, EQ's evidence;
  the net tracker (vpy Tracker, COAST_H h2 env) and EQ (q2b params) update; FU arbitrates / syncs.
Env: FU_<NAME> (fu.FDEF), Q_<NAME> (eq.DEF, on top of q2b), VPY_THREADS. Out t7r/out/:
  TAG.trk_aligned_FU{SUF}.jsonl (FU), TAG.trk_aligned_H{SUF}.jsonl (the net tracker's own output),
  TAG.trk_aligned_E{SUF}.jsonl (EQ's own output). Row format as t7h (score with score_r.py).
Timing per frame (ms): epi (Rust), h (vcore tracker update), e (EQ without epi), fix (gate), fu, netpre/netpost (CPU
around the net, Python), net (forward pass, CPU torch; on the robot the NPU)."""
import sys, os, json, time
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/vpy_t7r')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7g')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
import numpy as np, cv2
import vpy
assert 't7r' in vpy.__file__, vpy.__file__
from collections import deque
from common import frames, K
import epi_cue as EC
from eq import DEF as QDEF
from fu import Fusion, FDEF, NW, NH
import torch
from motion_net import Runner
import fix_g
torch.set_num_threads(1); cv2.setNumThreads(1)
vpy.set_threads(int(os.environ.get('VPY_THREADS', '1')))

tag, suf = sys.argv[1], sys.argv[2]
f0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0; f1 = int(sys.argv[4]) if len(sys.argv) > 4 else None
Q = dict(S_HI=6.0, C_MIN=2.0, NPIX=6, PROB_PX=8.0, PROB_ROT=0.15, TENT=1)   # T7q q2b
Q.update({k: type(v)(os.environ['Q_' + k]) for k, v in QDEF.items() if 'Q_' + k in os.environ})
FP = {k: type(v)(os.environ['FU_' + k]) for k, v in FDEF.items() if 'FU_' + k in os.environ}
print('Q', Q, 'FU', FP, 'COAST_H', os.environ.get('COAST_H'), flush=True)
CH = [None]
EC.epi_channels = lambda *a, **k: CH[0]      # the net gets the precomputed (Rust) channels
net = Runner('Be7f'); assert net.epi
FX = fix_g.Fix('epi:mean:0.1')
trk = vpy.Tracker(np.ascontiguousarray(K))
fu = Fusion(K, Q, FP)
Kn = K.astype(float).copy(); Kn[:2] *= NW / 360.0
OD = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7r/out'
outs = {k: open(f'{OD}/{tag}.trk_aligned_{k}{suf}.jsonl', 'w') for k in ('FU', 'H', 'E')}
HFs, HS, HL = deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1)
f64 = lambda a: np.ascontiguousarray(a, np.float64)
prev = None; nn = 0; floor_prev = None; mism = 0
for fr in frames(tag, f0, f1):
    i = fr['i']; T = {}
    rgb = cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, (NW, NH), interpolation=cv2.INTER_AREA)
    rel, stp, gap = fr['rel'], fr['stp'], fr['gap']
    HFs.append(small); HS.append(None if gap else (rel, stp)); HL.append((fr['normal'], fr['height']))
    no = None; s = c1 = None; ep = None
    epi_frame = prev is not None and nn % 2 == 0
    if epi_frame:
        t0 = time.perf_counter()
        past = mid = None
        if len(HFs) >= 3 and HS[-1] is not None:
            _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(list(HFs), list(HS), list(HL))
        cv = lambda q: None if q is None else (q[0], f64(q[1]), f64(q[2]), f64(q[3]), float(q[4]))
        s, c1 = vpy.epi_score(HFs[-1], HFs[-2], f64(rel), f64(stp), f64(floor_prev[0]), float(floor_prev[1]), f64(Kn), cv(past), cv(mid))
        T['epi'] = (time.perf_counter() - t0) * 1000
        ep = np.stack([np.log1p(s) / 4, np.log1p(c1) / 4], -1).astype(np.float32); CH[0] = ep
        t0 = time.perf_counter()
        no = net(rgb, prev, rel, stp, floor_prev[0], floor_prev[1], K, None, None)
        T['netall'] = (time.perf_counter() - t0) * 1000
        T['netpre'] = 1000 * net.timing['pre'][-1]; T['netpost'] = 1000 * net.timing['post'][-1]
        t0 = time.perf_counter(); no = FX(no, ep, trk); T['fix'] = (time.perf_counter() - t0) * 1000
    nn += 1
    # FU prediction + gate for the net tracker
    t0 = time.perf_counter()
    g = fu.predict(fr)
    if fu.want_h_drop():
        trk.force_drop('fu'); fu.h_far = 0
    if g is not None: trk.set_gate(g)
    T['fu'] = (time.perf_counter() - t0) * 1000
    Hm = K @ (rel + np.outer(stp, fr['normal']) / max(fr['height'], 1e-6)) @ np.linalg.inv(K)
    rn = None
    if no is not None:
        rn = {'mask': np.ascontiguousarray(no['mask'], np.uint8), 'light': np.ascontiguousarray(no['light'], np.float32),
              'q_lo': np.ascontiguousarray(no['q_lo'], np.float32), 'light_lo': np.ascontiguousarray(no['light_lo'], np.float32)}
    t0 = time.perf_counter()
    st, u, v, sc, half = trk.update(np.ascontiguousarray(rgb), np.ascontiguousarray(Hm), (float(-fr['normal'][0]), float(-fr['normal'][1])), rn)
    T['h'] = (time.perf_counter() - t0) * 1000
    om = trk.object_mask if st == 'track' else None
    hbb = None
    if om is not None and om.any():
        ys, xs = np.nonzero(om); hbb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    # EQ on the shared cue
    fu.e.ext = (s, c1) if s is not None else None
    if prev is not None and (fu.e.nf % 2 == 0) != epi_frame: mism += 1   # EQ's epi frames must be the net frames
    t0 = time.perf_counter()
    eo = fu.e.update(fr)
    T['e'] = (time.perf_counter() - t0) * 1000
    # FU
    t0 = time.perf_counter()
    ev = ((s >= fu.P['S_HI']) & (c1 >= fu.P['C_MIN'])) if s is not None else None
    if ev is not None and ev.sum() > 0.25 * max((c1 >= fu.P['C_MIN']).sum(), 1): ev = None   # global change: unknown (as EQ)
    gray = cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2GRAY) if fu.P['SYNC'] else None
    fo = fu.step(fr, (st, u, v, int(trk.misses), int(trk.hits), int(half)), bool(trk.tracking), om, eo, epi_frame, ev, gray)
    T['fu'] += (time.perf_counter() - t0) * 1000
    rs = T.get('epi', 0) + T['h'] + T['e'] + T.get('fix', 0) + T['fu'] + T.get('netpre', 0) + T.get('netpost', 0)
    base = {'i': i, 'sim_t': fr['sim_t'], 'score': None, 'net': no is not None, 'rs_ms': round(rs, 2), 'net_ms': round(T.get('netall', 0), 2)}
    outs['FU'].write(json.dumps(dict(base, st=fo['st'], u=fo['u'], v=fo['v'], half=fo['half'], misses=fo['misses'], still=0, ntg=0,
                                     bb=fo['bb'] if fo['bb'] is not None else (hbb if fo['src'] == 'h' else None), src=fo['src'], fu=fu.last,
                                     T={k: round(x, 2) for k, x in T.items()})) + '\n')
    outs['H'].write(json.dumps(dict(base, st=st, u=u, v=v, half=half, misses=int(trk.misses), still=int(trk.still_frames), ntg=int(len(trk.tg_pts)), bb=hbb)) + '\n')
    outs['E'].write(json.dumps(dict(base, st=eo['st'], u=eo['u'], v=eo['v'], half=eo['half'], misses=eo['misses'], still=eo['still'], ntg=eo['ntg'], bb=eo['bb'], q=fu.e.last)) + '\n')
    prev = rgb; floor_prev = (fr['normal'], fr['height'])
    if i % 1000 == 0:
        for o in outs.values(): o.flush()
        print(i, fo['st'], fo['src'], 'mism', mism, flush=True)
for o in outs.values(): o.close()
print('done mism', mism)
