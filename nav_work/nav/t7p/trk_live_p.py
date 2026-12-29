"""t7p/trk_live_p.py OUT_JSONL: copy of t7o/trk_live.py + the T7p fixes (t7p/gate_p.py, env STILLW / SACC / NM, all off =
as T7o) on the t7p vpy build (vcore + set_gate / force_drop). Extra jsonl fields: gate (per net frame), rate, w_still, ox, oy.
t7o/trk_live.py OUT_JSONL: design 055 T7o - the real tracker LIVE in the twin (sidecar to vnav-twin FOLLOW_REAL=1).
Per frame the same pipeline as t7h/trk_h.py (net Be7f every 2nd frame with the epi cue history, fix_g FIX, vcore
NetTracker from t7h/vpy_t7h with the COAST_H env), but on the live head camera (port 7901, own reader) instead of a
recording. Render time of each frame from the twin's CAM_STAMP_LOG (env, "port sent render sim_t wall"; wall ->
CLOCK_MONOTONIC with this process's realtime-monotonic offset); the head attitude / odometry from robotd (own
robot.subscribe, 50 Hz) interpolated at render time + HEAD_LAG_MS (0; T7 sync: -2..+2 ms). Frames are processed in
order; when more than MAXQ (2) are waiting the older ones are skipped (logged).
Out per processed frame: UDP datagram to 127.0.0.1:REAL_PORT (7911) for vnav-twin (see follow.rs Real) and a row in
OUT_JSONL (trk_h fields + timing: recv/out - render ms, skipped, queue). Drop requests from vnav-twin (UDP REAL_BACK
7912, {"drop": id}) restart the tracker (new vpy.Tracker; the net / epi history kept).
Hint: the floor point under the bottom of the tracker's object mask (column = its point) when that bottom is > 12 px
above the image bottom and the ray hits the floor within HINT_MAX (4 m): [d, 0.15 d] (REAL_HINT=0: none)."""
import sys, os, json, time, math, socket, struct, threading, zlib
from collections import deque
import numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7g')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7p/vpy_t7p')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7p')
from cam import cam_pose, pix_dir, F as FPX, CX, CY
import vpy
assert 't7p' in vpy.__file__, vpy.__file__
from gate_p import Gate
import torch
from motion_net import Runner
import epi_cue as EC
import fix_g
_epi_last = [None]
_epi_f = EC.epi_channels
def _epi_wrap(*a, **k):
    r = _epi_f(*a, **k); _epi_last[0] = r; return r
EC.epi_channels = _epi_wrap
torch.set_num_threads(1)
vpy.set_threads(int(os.environ.get('VPY_THREADS', '1')))

OUT = sys.argv[1]
STAMPS = os.environ['CAM_STAMP_LOG']
FIX = os.environ.get('FIX', 'epi:mean:0.1'); NETN = os.environ.get('NET', 'Be7f')
REAL_PORT = int(os.environ.get('REAL_PORT', '7911')); REAL_BACK = int(os.environ.get('REAL_BACK', '7912'))
HEAD_LAG = float(os.environ.get('HEAD_LAG_MS', '0')) * 1e6
MAXQ = int(os.environ.get('MAXQ', '2')); HINT = os.environ.get('REAL_HINT', '1') == '1'; HINT_MAX = float(os.environ.get('HINT_MAX', '4'))
W, H = 640, 360
DUCK = os.path.expanduser('~/.cache/duck-sim')
mono = lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC)
OFF = time.time_ns() - mono()


# ---- robotd states
RS = deque(maxlen=300); RS_lock = threading.Lock()
def robotd():
    while True:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.connect(f'{DUCK}/duck-a.sock'); break
        except OSError:
            time.sleep(1)
    s.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "method": "robot.subscribe", "params": {"hz": 50}}) + '\n').encode())
    f = s.makefile('rb')
    for l in f:
        try: v = json.loads(l)
        except ValueError: continue
        if v.get('method') != 'robot.state': continue
        p = v['params']
        try:
            o = p['odom']['position']
            row = (int(p['t_ns']), float(o[0]), float(o[1]), float(p['odom']['yaw']), float(o[2]), np.array(p['safety']['gravity'], float),
                   np.array(p['frames']['tof']['pos'], float), np.array(p['frames']['tof']['quat'], float))
        except (KeyError, TypeError):
            continue
        with RS_lock: RS.append(row)


def state_at(t):
    """robotd state interpolated at CLOCK_MONOTONIC t (ns) -> (head dict for cam.py, odom (x, y, yaw), age ms of the newest state)"""
    with RS_lock: L = list(RS)
    ts = [r[0] for r in L]
    k = int(np.searchsorted(ts, t, side='right')) - 1
    if k < 0: a = b = L[0]; f = 0.0
    elif k >= len(L) - 1: a = b = L[-1]; f = 0.0
    else:
        a, b = L[k], L[k + 1]; f = (t - a[0]) / max(b[0] - a[0], 1)
    li = lambda x, y: x + f * (y - x)
    dy = (b[3] - a[3] + math.pi) % (2 * math.pi) - math.pi
    qb = b[7] if a[7] @ b[7] >= 0 else -b[7]
    q = li(a[7], qb); q /= np.linalg.norm(q)
    hd = {'now_quat': q, 'now_grav': li(a[5], b[5]), 'now_h': li(a[4], b[4]), 'tof_pos': li(a[6], b[6])}
    return hd, (li(a[1], b[1]), li(a[2], b[2]), a[3] + f * dy), (L[-1][0] - t) / 1e6


# ---- camera frames
Q = deque(); Q_cv = threading.Condition(); PORT = [None]
def recv(sk, k):
    b = bytearray()
    while len(b) < k:
        c = sk.recv(k - len(b))
        if not c: raise EOFError
        b += c
    return bytes(b)
def camera():
    sk = None
    for _ in range(300):
        try: sk = socket.create_connection(("127.0.0.1", 7901), timeout=30); break
        except OSError: time.sleep(1)
    PORT[0] = sk.getsockname()[1]
    sent = -1; last = None
    try:
        while True:
            fr = recv(sk, struct.unpack("<I", recv(sk, 4))[0]); sent += 1; tm = mono()
            c = zlib.crc32(fr)
            if c == last: continue
            last = c
            with Q_cv: Q.append((sent, tm, fr)); Q_cv.notify()
    except (EOFError, OSError, socket.timeout):
        with Q_cv: Q.append(None); Q_cv.notify()


# ---- stamps (render sim time, wall) for this reader's port
STP = {}; _sf = [None, b'']
def stamps_poll():
    if _sf[0] is None:
        if not os.path.exists(STAMPS): return
        _sf[0] = open(STAMPS, 'rb')
    _sf[1] += _sf[0].read()
    *done, _sf[1] = _sf[1].split(b'\n')
    for l in done:
        a = l.split()
        if len(a) >= 5 and int(a[0]) == PORT[0]:
            STP[int(a[1])] = (float(a[3]), float(a[4]))


threading.Thread(target=robotd, daemon=True).start()
threading.Thread(target=camera, daemon=True).start()
tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(('127.0.0.1', REAL_BACK)); rx.setblocking(False)
while not RS: time.sleep(0.05)

K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]])
P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
net = Runner(NETN); trk = vpy.Tracker(np.ascontiguousarray(K)); FX = fix_g.Fix(FIX)
out = open(OUT, 'w')
G = Gate(pix_dir, FPX)
print('gate cfg', G.cfg(), flush=True)
prev = None; nn = 0; pose_prev = None; floor_prev = None; simt_prev = None
HF, HS, HL = deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1)
seq = 0; lock_id = 0; was_track = False; still_base = 0; nproc = 0; nskip = 0; ndrop = 0
print('trk_live: started', NETN, FIX, 'port', REAL_PORT, flush=True)
while True:
    # drop requests
    try:
        while True:
            m, _ = rx.recvfrom(4096); d = json.loads(m)
            if d.get('drop') == lock_id and was_track:
                still_base += trk.drops.get('net_still', 0) + trk.drops.get('w_still', 0)
                trk = vpy.Tracker(np.ascontiguousarray(K)); was_track = False; ndrop += 1
                print('drop request: tracker restarted, lock', lock_id, flush=True)
    except (BlockingIOError, ValueError):
        pass
    with Q_cv:
        while not Q: Q_cv.wait(1.0)
        skipped = 0
        while len(Q) > MAXQ and Q[0] is not None:
            Q.popleft(); skipped += 1
        item = Q.popleft(); qlen = len(Q)
    if item is None: break
    nskip += skipped
    sent, recv_ns, fr = item
    t_wait = mono()
    while sent not in STP and mono() - t_wait < 150e6:
        stamps_poll()
        if sent not in STP: time.sleep(0.003)
    if sent in STP:
        sim_t, wall = STP.pop(sent); render_ns = int(wall * 1e9 - OFF); stamped = True
    else:
        sim_t, render_ns, stamped = None, recv_ns - 50_000_000, False
    tq = render_ns + HEAD_LAG
    t_wait = mono()
    while RS[-1][0] < tq and mono() - t_wait < 60e6: time.sleep(0.002)
    hd, od, age = state_at(tq)
    C, Rwc = cam_pose(hd, od[0], od[1], od[2], now=True)
    Rc = Rwc @ P
    G.pose(sim_t, Rwc)
    gap = pose_prev is None or simt_prev is None or sim_t is None or sim_t - simt_prev > 0.2
    if gap: rel, stp = np.eye(3), np.zeros(3)
    else:
        R0, C0 = pose_prev; rel = Rc.T @ R0; stp = Rc.T @ (C0 - C)
    normal = Rc.T @ np.array([0, 0, -1.0]); height = float(C[2])
    rgb = cv2.rotate(cv2.cvtColor(np.frombuffer(fr, np.uint8).reshape(H, W, 2), cv2.COLOR_YUV2RGB_UYVY), cv2.ROTATE_90_CLOCKWISE)
    t_proc = mono()
    HF.append(rgb); HS.append(None if gap else (rel, stp)); HL.append((normal, height))
    no = None; tn = 0.0
    if prev is not None and nn % 2 == 0:
        t0 = time.perf_counter(); past = mid = None
        if net.epi and len(HF) >= 3 and HS[-1] is not None:
            _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(list(HF), list(HS), list(HL))
        no = net(rgb, prev, rel, stp, floor_prev[0], floor_prev[1], K, past, mid)
        tn = (time.perf_counter() - t0) * 1000
        ep = _epi_last[0] if net.epi else None; _epi_last[0] = None
        if ep is None: ep = np.zeros(no['q_lo'].shape + (2,), np.float32)
        no = FX(no, ep, trk)
        gm = G.gate(sim_t, no['mask'], ep, Rwc)
        if gm is not None: trk.set_gate(np.ascontiguousarray(gm, np.uint8))
    nn += 1
    Hm = K @ (rel + np.outer(stp, normal) / max(height, 1e-6)) @ np.linalg.inv(K)
    rn = None
    if no is not None:
        rn = {'mask': np.ascontiguousarray(no['mask'], np.uint8), 'light': np.ascontiguousarray(no['light'], np.float32),
              'q_lo': np.ascontiguousarray(no['q_lo'], np.float32), 'light_lo': np.ascontiguousarray(no['light_lo'], np.float32)}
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
                        if math.hypot(pf_[0] - C[0], pf_[1] - C[1]) < HINT_MAX: flw = pf_[:2]
        if G.still(sim_t, (lock_id, trk.lock_path), track, ray, flw, half, (od[0], od[1])):
            trk.force_drop('w_still'); track = False; st = 'acquire'; w_still = True
            print('w_still drop, lock', lock_id, 't', sim_t, flush=True)
    was_track = track
    om = trk.object_mask; bb = None
    if track and om is not None and om.any():
        ys, xs = np.nonzero(om); bb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    b_r = None; hint = None; inimg = False
    if track:
        C0_, R0_ = cam_pose(hd, 0.0, 0.0, 0.0, now=True)
        d = pix_dir(R0_, np.array([u]), np.array([v]))[0]; b_r = float(math.atan2(d[1], d[0]))
        inimg = bool(0 <= u < 360 and 0 <= v < 640)
        if HINT and bb is not None and bb[3] < 640 - 12:
            db = pix_dir(R0_, np.array([float(np.clip(u, bb[0], bb[2]))]), np.array([float(bb[3])]))[0]
            if db[2] < -0.02:
                Pf = C0_ + db * (C0_[2] / -db[2]); dd = float(np.hypot(Pf[0], Pf[1]))
                if dd < HINT_MAX: hint = [round(dd, 3), round(0.15 * dd, 3)]
    out_ns = mono(); seq += 1
    still_n = still_base + trk.drops.get('net_still', 0) + trk.drops.get('w_still', 0)
    msg = {'seq': seq, 'render_ns': render_ns, 'recv_ns': recv_ns, 'out_ns': out_ns, 'track': track, 'b_r': b_r, 'yaw_r': float(od[2]),
           'hint': hint, 'id': lock_id, 'still_n': still_n, 'inimg': inimg}
    tx.sendto(json.dumps(msg).encode(), ('127.0.0.1', REAL_PORT))
    out.write(json.dumps({'seq': seq, 'sent': sent, 'sim_t': sim_t, 'stamped': stamped, 'st': st, 'u': u, 'v': v, 'half': half, 'score': sc,
                          'misses': int(trk.misses), 'still': int(trk.still_frames), 'ntg': int(len(trk.tg_pts)), 'bb': bb, 'net': no is not None,
                          'rs_ms': round(tr, 2), 'net_ms': round(tn, 1), 'path': trk.lock_path, 'fx': FX.last, 'id': lock_id, 'b_r': b_r, 'hint': hint,
                          'yaw_r': float(od[2]), 'recv_ms': round((recv_ns - render_ns) / 1e6, 1), 'start_ms': round((t_proc - render_ns) / 1e6, 1),
                          'out_ms': round((out_ns - render_ns) / 1e6, 1), 'state_age_ms': round(age, 1), 'skipped': skipped, 'q': qlen,
                          'drops': trk.drops, 'gate': G.last if no is not None else None, 'rate': round(G.rate, 1), 'w_still': w_still,
                          'ox': round(float(od[0]), 3), 'oy': round(float(od[1]), 3)}) + '\n')
    prev = rgb; pose_prev = (Rc, C); floor_prev = (normal, height); simt_prev = sim_t
    nproc += 1
    if nproc % 300 == 0: out.flush(); print(nproc, 'frames, skipped', nskip, st, flush=True)
out.close()
print('trk_live done: processed', nproc, 'skipped', nskip, 'drop requests', ndrop)
