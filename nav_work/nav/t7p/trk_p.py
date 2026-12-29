# t7p/trk_p.py TAG aligned: copy of t7h/trk_h.py on a T7o recording (t7o/runs) with the t7p vpy build and the T7p fixes
#   (t7p/gate_p.py, env STILLW / SACC / NM; open loop, for choosing NM_N / NM_M); out t7p/runs/TAG.trk_aligned_NET{SUF}.jsonl.
# t7h/trk_h.py: copy of t7g/trk_g.py importing vpy from t7h/vpy_t7h (vcore with the T7h COAST_H rule, env; off = as before);
#   output runs/TAG.trk_MODE_NET{SUF}.jsonl as before (use SUF _h*). DUMPN forced off.
# t7g/trk_g.py: copy of t7f/trk_n7f.py + dumps for the T7g wrong-lock analysis (net mask packbits, q_lo, epi channels at the
# net's size per net frame -> t7g/dump/TAG_SUF_cNN.npz; candidates per net frame in the jsonl) and an optional fix (env FIX,
# applied to the net output before the tracker sees it; FIX=0 = unchanged). Out runs/TAG.trk_MODE_NET{SUF}.jsonl (env SUF).
# t7f/trk_n7f.py: copy of t7n/trk_n.py + a frame history for nets with epi (past / mid frames, epi_cue.history_pairs; sensors' steps as the tracker's).
# t7n/trk_n.py: copy of t7/trk.py with the net from env NET (default Bb); output runs/TAG.trk_MODE_NET.jsonl (score with t7/score.py TAG MODE_NET).
"""t7/trk.py TAG MODE [F0 F1]: design 055 T7 offline - the real tracker (netBb18: motion net Bb every 2nd frame in Python/torch,
the Rust port vcore NetTracker through vpy; its algorithm untouched) on a recorded twin run's head camera frames.
Camera step / floor for the tracker from what the robot has (robotd: head-in-trunk quaternion, gravity, trunk height,
odometry; g7/cam.py camera pose), at the frame's time:
  MODE aligned: robotd state interpolated at the frame's render stamp (monotonic) + the measured head lag (TAG.sync.json);
  MODE naive:   the newest robotd state at the moment the frame was received.
K: f = 180 / tan(22.5 deg) (twin camera, design 055 sec. 18), centre (179.5, 319.5). Frames are fed at the twin's rate
(every render, 16.7 Hz). Out: runs/TAG.trk_MODE.jsonl, one row per frame (state, u, v, half, score, misses, still,
n target points, object-mask bbox, rust ms, net ms)."""
import sys, os, json, time, math
import numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7g')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
sys.path.insert(0, os.path.expanduser('~/MicroduckLab/vision-rs'))
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7p/vpy_t7p')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7p')
from load import load, robotd_at, latest_before, RUNS
from cam import cam_pose, pix_dir, F as FPX, CX, CY
RUNS = os.environ.get('TRK_RUNS', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7o/runs'); OUTD = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7p/runs'
import vpy
assert 't7p' in vpy.__file__, vpy.__file__
from gate_p import Gate
import torch
from motion_net import Runner
import epi_cue as EC
_epi_last = [None]
_epi_f = EC.epi_channels
def _epi_wrap(*a, **k):
    r = _epi_f(*a, **k); _epi_last[0] = r; return r
EC.epi_channels = _epi_wrap
FIX = os.environ.get('FIX', '0'); SUF = os.environ.get('SUF', '')
import fix_g
DD = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7g/dump'
DUMPN = False
buf = {'i': [], 'mask': [], 'q': [], 'epi': []}
def flush_buf(c):
    if DUMPN and buf['i']:
        np.savez_compressed(f'{DD}/{tag}{SUF}_c{c:02d}.npz', i=np.array(buf['i']), mask=np.array(buf['mask']), q=np.array(buf['q']), epi=np.array(buf['epi']))
    for k in buf: buf[k].clear()
from collections import deque
torch.set_num_threads(1)
vpy.set_threads(int(os.environ.get('VPY_THREADS', '1')))

tag, mode = sys.argv[1], sys.argv[2]
DBG = set(int(x) for x in os.environ['TRK_DBG'].split(',')) if os.environ.get('TRK_DBG') else None
D = load(tag, RUNS); R, F = D['R'], D['F']
sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
n = len(F['path']); f0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0; f1 = int(sys.argv[4]) if len(sys.argv) > 4 else n
if mode == 'aligned':
    S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
else:
    S = latest_before(R, F['recv_mono'])
K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]])
P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])   # cv2 camera axes (x right, y down, z forward) in cam.py's (forward, left, up)
NETN = os.environ.get('NET', 'Bb'); net = Runner(NETN)
trk = vpy.Tracker(np.ascontiguousarray(K))
DUMP = os.environ.get('TRK_DUMP')
if DUMP:
    open(DUMP, 'wb').close(); np.ascontiguousarray(K, np.float64).tofile(DUMP + '.K')
out = open(f'{OUTD}/{tag}.trk_{mode}_{NETN}{SUF}.jsonl', 'w')
G = Gate(pix_dir, FPX); print('gate cfg', G.cfg(), flush=True); lock_id = 0; was_track = False
FX = fix_g.Fix(FIX)
prev = None; nn = 0; pose_prev = None; floor_prev = None
HF, HS, HL = deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1)
for i in range(f0, f1):
    hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, S['odom'][i][0], S['odom'][i][1], S['odom'][i][2], now=True)
    Rc = Rwc @ P
    sim_t = float(F['sim_t'][i]); G.pose(sim_t, Rwc)
    gap = pose_prev is None or F['sim_t'][i] - F['sim_t'][i - 1] > 0.2
    if gap:
        rel, stp = np.eye(3), np.zeros(3)
    else:
        R0, C0 = pose_prev
        rel = Rc.T @ R0; stp = Rc.T @ (C0 - C)
    normal = Rc.T @ np.array([0, 0, -1.0]); height = float(C[2])
    rgb = cv2.cvtColor(cv2.imread(F['path'][i]), cv2.COLOR_BGR2RGB)
    HF.append(rgb); HS.append(None if gap else (rel, stp)); HL.append((normal, height))
    no = None; tn = 0.0
    if prev is not None and nn % 2 == 0:
        t0 = time.perf_counter()
        past = mid = None
        if net.epi and len(HF) >= 3 and HS[-1] is not None:
            _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(list(HF), list(HS), list(HL))
        no = net(rgb, prev, rel, stp, floor_prev[0], floor_prev[1], K, past, mid)
        tn = (time.perf_counter() - t0) * 1000
        ep = _epi_last[0] if net.epi else None; _epi_last[0] = None
        if ep is None: ep = np.zeros(no['q_lo'].shape + (2,), np.float32)
        if DUMPN:
            buf['i'].append(i); buf['mask'].append(np.packbits(no['mask'] > 0)); buf['q'].append(no['q_lo'].astype(np.float16)); buf['epi'].append(ep.astype(np.float16))
        no = FX(no, ep, trk)
        gm = G.gate(sim_t, no['mask'], ep, Rwc)
        if gm is not None: trk.set_gate(np.ascontiguousarray(gm, np.uint8))
    nn += 1
    Hm = K @ (rel + np.outer(stp, normal) / max(height, 1e-6)) @ np.linalg.inv(K)
    rn = None
    if no is not None:
        rn = {'mask': np.ascontiguousarray(no['mask'], np.uint8), 'light': np.ascontiguousarray(no['light'], np.float32),
              'q_lo': np.ascontiguousarray(no['q_lo'], np.float32), 'light_lo': np.ascontiguousarray(no['light_lo'], np.float32)}
    if DUMP:   # replay file for vcore/examples/replay.rs (same layout as vision-sim debug/rust_port/dual_tracker.py DUAL_DUMP)
        with open(DUMP, 'ab') as fd:
            nh, nw = rn['q_lo'].shape if rn is not None else (0, 0)
            np.array([i, rn is not None, 640, 360, nh, nw], np.int32).tofile(fd)
            np.ascontiguousarray(rgb).tofile(fd); np.ascontiguousarray(Hm, np.float64).tofile(fd); np.array([-normal[0], -normal[1]], np.float64).tofile(fd)
            if rn is not None:
                rn['mask'].tofile(fd); rn['light'].tofile(fd); rn['q_lo'].tofile(fd); rn['light_lo'].tofile(fd)
    t0 = time.perf_counter()
    st, u, v, sc, half = trk.update(np.ascontiguousarray(rgb), np.ascontiguousarray(Hm), (float(-normal[0]), float(-normal[1])), rn)
    tr = (time.perf_counter() - t0) * 1000
    track = st == 'track'
    if track and not was_track: lock_id += 1
    w_still = False
    if G.stillw:
        ray = flw = None
        if track:
            ray = pix_dir(Rwc, np.array([u]), np.array([v]))[0]
            om_ = trk.object_mask
            if om_ is not None and om_.any():
                ys_, xs_ = np.nonzero(om_)
                if ys_.max() < 640 - 12:
                    db_ = pix_dir(Rwc, np.array([float(np.clip(u, xs_.min(), xs_.max()))]), np.array([float(ys_.max())]))[0]
                    if db_[2] < -0.02:
                        pf_ = C + db_ * (C[2] / -db_[2])
                        if math.hypot(pf_[0] - C[0], pf_[1] - C[1]) < 4.0: flw = pf_[:2]
        if G.still(sim_t, (lock_id, trk.lock_path), track, ray, flw, half, (S['odom'][i][0], S['odom'][i][1])):
            trk.force_drop('w_still'); track = False; st = 'acquire'; u = v = None; w_still = True
    was_track = track
    om = trk.object_mask
    bb = None
    if st == 'track' and om is not None and om.any():
        ys, xs = np.nonzero(om); bb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    out.write(json.dumps({'i': i, 'sim_t': float(F['sim_t'][i]), 'st': st, 'u': u, 'v': v, 'half': half, 'score': sc,
                          'misses': int(trk.misses), 'still': int(trk.still_frames), 'ntg': int(len(trk.tg_pts)), 'bb': bb,
                          'net': no is not None, 'rs_ms': round(tr, 2), 'net_ms': round(tn, 1), 'path': trk.lock_path, 'cands': [[round(c[0], 1), round(c[1], 1), round(c[2], 2), round(c[3], 2), c[4], round(c[5], 1), c[7], round(c[8], 2), c[9], c[10]] for c in trk.cands] if no is not None else None, 'fx': FX.last, 'id': lock_id, 'gate': G.last if no is not None else None, 'rate': round(G.rate, 1), 'w_still': w_still, 'sdbg': G.sdbg}) + '\n')
    if DBG and i in DBG:
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if no is not None:
            vis[no['mask'] > 0] = (0.5 * vis[no['mask'] > 0] + (0, 0, 127)).astype(np.uint8)
        for cd in trk.cands:
            cv2.circle(vis, (int(cd[0]), int(cd[1])), 6, (255, 255, 0), 2)
            cv2.putText(vis, f'{cd[4]} {np.hypot(cd[2], cd[3]):.1f}', (int(cd[0]) + 6, int(cd[1])), 0, 0.4, (255, 255, 0), 1)
        if st == 'track': cv2.drawMarker(vis, (int(u), int(v)), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
        print(i, st, 'cands', [(round(c[0]), round(c[1]), c[4], round(float(np.hypot(c[2], c[3])), 1), c[6], round(c[8], 2), c[9], c[10]) for c in trk.cands], 'netpx', int(no['mask'].sum()) if no is not None else None)
        cv2.imwrite(f'{RUNS}/../dbg_trk_{i}.jpg', vis)
    prev = rgb; pose_prev = (Rc, C); floor_prev = (normal, height)
    if i % 500 == 0: out.flush(); print(i, st, flush=True)
    if len(buf['i']) >= 500: flush_buf(buf['i'][0] // 1000)
flush_buf(buf['i'][0] // 1000 if buf['i'] else 99)
out.close()
