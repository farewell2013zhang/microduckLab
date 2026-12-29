"""t34/trk_live34.py = t29/trk_live29.py + T34 static-object memory (made by t34/mkl34.py; see there). Header of trk_live29:
t29/trk_live29.py = t28/trk_live28.py with t29/trust29 (T29 TOFV / NUQ; all off = trk_live28 = c3m3). Extra hooks, set EVERY frame on the
current TR (re-created on nav drops): TR.fr29 = dict(i, sim_t = frame render sim time, Rc, C = the camera pose used for Hm) (None when the frame
has no sim time), TR.Tf = live ToF rows (tof29.TofLive on the nav log OUT with '.live.jsonl' -> '.jsonl', complete lines only, same per-row
code as tof29.rec), TR.K29 = K. trust29 uses only the newest row with t <= frame sim_t + 0.02 (tof29.row_at, as offline) and earlier rows.
REPLAY: rows from t9/runs/REPLAY.jsonl, released up to frame sim_t + 0.02 (TOF_LIMIT) -> same rows as offline tof29.rec. Row field 'tof_ms'.
t28/trk_live28.py = t27/trk_live27.py with t28/trust28 (T28 chain-force switches CSC / CNT, CSCK=all online; off = trk_live27).
Hooks: TR.nraw_m = raw net mask (before the epi gate) on each net frame; TR.rel_now = this frame's sensor camera step (None on a gap),
set every frame (TR is re-created on nav drops); REPLAY sets TR.tag = REPLAY (CSCK=loro check).
t27/trk_live27.py = t26c/trk_live26c.py with t27/trust27 (T27 memory-relock switches MEARN / MFAIL / MUNK; all off = trk_live26c).
t26c/trk_live26c.py = t18/trk_live17.py + T26b V3 camera-step check from the picture (MSF; default off = trk_live17 exactly).
MSF=pc MSF_MASK=1 MSF_CAP=4 MSF_BOX=0.25 MSF_BIG=0.02 MSF_TEX=0.0586 (= t26b v3): the sensors' camera step (rel) is corrected by phase
correlation of the 160x90 grey pictures (t26b/msf26b.refine_m), with past-mover regions left out (previous raw net mask | lock object mask,
or SHOLD memory mask, carried by the sensors' step; widened to the lock box and to boxes of raw blobs >= 2 % of the view, margin 0.25 x box
side + 3 net px; dilated 3 net px); skipped (sensors' step) when the unmasked textured share < MSF_TEX. Same code as t26b/trk_r26b.py.
Rows add 'sf' [status 0 none/1 kept sensors/2 corrected/3 tex skip, masked share, tex share] and 'sf_ms'.
REPLAY=TAG (check only): the same per-frame code on a recording (t9/runs, REALSTEP=real steps from t19/res/rs_TAG.npz, recorded pose for
trust) without sockets / threads; R8=1 rounds net outputs as the offline net cache (8-bit q_lo / light_lo / light, float16 scs);
F1MAX limits frames. Rows then carry 'i'. Original doc follows."""
"""t17/trk_live17.py = t16/trk_live16.py + T17 CONF output gate (obs_now -> st observe, track False to follow).
t16/trk_live16.py = t13d/trk_live13d.py with t17/trust17 (HLD from env; TRUST_IMPL=py needed for HLD).
t13d/trk_live13d.py OUT_JSONL: = t13a/trk_live13.py + T13d flags SHW / TRX (t13d/trust13d.py; camera pose to the module),
TRUST_IMPL=py|rs (rs = vcore trust.rs via vpy.TrustRs, same decisions), VPY_DIR default t13d/vpy_t13d, row field 'x' (T13d events).
t13a/trk_live13.py OUT_JSONL: = t11/trk_live11.py + T13a flags TRUST / ACQ / SHOLD (t13a/trust13.py, default off = trk_live11;
VPY_DIR default t13a/vpy_t13a, which has set_force). Rows add 'tr' (trust info) and 'tr_ms'.
t11/trk_live11.py OUT_JSONL: design 055 T11 = t9/trk_live9.py + appearance cue A1 APP=llr:TAU[:ALPHA:KMIN] (default 0 = off;
Rust vpy.AppModel = vcore::appear, same decisions as t11/app_g.py): net blobs within the tracker's reach that look like the rest
of the scene and not like the locked target are removed before the tracker, unless they lie where the target should be.
VPY_DIR default t11/vpy_t11 (APP off = output-identical to vpy_t9). Original doc follows.
t9/trk_live9.py OUT_JSONL: design 055 T9 = t8/trk_live8.py (h2, T7s speed path) with two flags, both off by default:
  F1  FIX=epi:mean:0.1:touch=T[b]  - the epi gate also on blobs touching the lock (tau T; 'b' = only while the lock's box
       touches the image border), never on the target's own blob (vpy_t9 epi_gate touch / border; vcore epi_gate_t).
  F2  REAL_AIM=bbox                - the bearing sent to vnav-twin (b_r, what the head centres) is the ray through the centre
       of the tracker's object-mask box instead of its lock point; when the box touches the left / right image border
       (x0 <= 1 / x1 >= 358, only one side) the aim column moves REAL_AIM_PULL (0.5) x half the box width further toward
       that border, so the head turns to pull the box inward. No box -> the lock point as before.
VPY_DIR default t9/vpy_t9 (flag off = output-identical to vpy_t7s3).
Original doc of t8/trk_live8.py follows.
t8/trk_live8.py OUT_JSONL: design 055 T8 = t7o/trk_live.py with the T7s speed path (vpy_t7s3, Rust epi_score on
the 90x160 history, FAST_NET=1 fast_s.net_call, FAST_FIX=2 vcore epi_gate; output-identical to h2 offline per T7s).
Original doc: t7o/trk_live.py OUT_JSONL: design 055 T7o - the real tracker LIVE in the twin (sidecar to vnav-twin FOLLOW_REAL=1).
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
VD = os.environ.get('VPY_DIR', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13d/vpy_t13d')
sys.path.insert(0, VD)
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7s')
from cam import cam_pose, pix_dir, F as FPX, CX, CY
import vpy
assert vpy.__file__.startswith(VD), vpy.__file__
import torch
from motion_net import Runner
import epi_cue as EC
import fix_g, fast_s
CH = [None]
EC.epi_channels = lambda *a, **k: CH[0]
FAST_FIX = int(os.environ.get('FAST_FIX', '2')); FAST_NET = int(os.environ.get('FAST_NET', '1'))
NW, NH = 90, 160
f64 = lambda a: np.ascontiguousarray(a, np.float64)
torch.set_num_threads(1); cv2.setNumThreads(1)
vpy.set_threads(int(os.environ.get('VPY_THREADS', '1')))

OUT = sys.argv[1]
STAMPS = os.environ.get('CAM_STAMP_LOG', '')
REPLAY = os.environ.get('REPLAY') or None; R8 = os.environ.get('R8') == '1'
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


if not REPLAY:
    threading.Thread(target=robotd, daemon=True).start()
    threading.Thread(target=camera, daemon=True).start()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(('127.0.0.1', REAL_BACK)); rx.setblocking(False)
    while not RS: time.sleep(0.05)

K = np.array([[FPX, 0, CX], [0, FPX, CY], [0, 0, 1.0]])
P = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
_fa = FIX.split(':'); assert _fa[:3] == ['epi', 'mean', '0.1'], FIX
TOUCH = float(_fa[3][6:].rstrip('b')) if len(_fa) > 3 else None; BORDER = len(_fa) > 3 and _fa[3].endswith('b')
AIM = os.environ.get('REAL_AIM', 'point'); PULL = float(os.environ.get('REAL_AIM_PULL', '0.5')); assert AIM in ('point', 'bbox')
assert FAST_FIX == 2 or TOUCH is None or FAST_FIX == 0
APPS = os.environ.get('APP', '0'); APP = None if APPS == '0' else vpy.AppModel(APPS)
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13a'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t11')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t13d')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t18')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t27'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t28')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t29')
import trust29 as trust13, tof29
TD = None   # T39 TURNDEF=HI:LO (t39/turndef39.py), default off
if os.environ.get('TURNDEF'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t39'); import turndef39; TD = turndef39.TurnDefer(os.environ['TURNDEF'])
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t34'); import smem34   # T34
SMON = os.environ.get('SMEM', '0') != '0'; SMTOF = SMON and os.environ.get('SMTOF', '0') == '1'
TOFON = os.environ.get('TOFV', '0') != '0' or os.environ.get('NUQ', '0') != '0' or SMTOF
TOFL = (tof29.TofLive(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs/{REPLAY}.jsonl' if REPLAY else (OUT[:-len('.live.jsonl')] + '.jsonl' if OUT.endswith('.live.jsonl') else OUT + '.nav')) if TOFON else None)
TOF_LIMIT = float(os.environ.get('TOF_LIMIT', '0.02'))
FXA = None   # T42 FIXATE=HI:LO:WIN:TMAX:THR[:BAN_S:BAN_DEG:MODE] (t42/fixate42.py): stop-and-look confirmation of new locks; default off
if os.environ.get('FIXATE'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t42'); import fixate42; FXA = fixate42.Fixate(os.environ['FIXATE'])
    if os.environ.get('BAN42B'):   # T42b (t42b/fixate42b.py): the ban acts only where the banned spot shows no colour change; default off
        sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t42b'); import fixate42b; FXA = fixate42b.FixateB(os.environ['FIXATE'], os.environ['BAN42B'])
EMO = None   # T43 EMO=log | gate spec (t43/emo43.py, t43/gate43.py): colour-edge motion verification of locks; default off
if os.environ.get('EMO'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t43'); import emo43; EMO = emo43.EMO(os.environ['EMO'], K, '')
BS = None; BSTOFL = None   # T40 BSCORE=MODEL:THR[:A] | log (t40/bscore40.py): unified lock-birth score, output only; default off
if os.environ.get('BSCORE'):
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t40'); import bscore40
    if os.environ.get('BS_TOF', '1') == '1':
        BSTOFL = TOFL if TOFL is not None else tof29.TofLive(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs/{REPLAY}.jsonl' if REPLAY else (OUT[:-len('.live.jsonl')] + '.jsonl' if OUT.endswith('.live.jsonl') else OUT + '.nav'))
    BS = bscore40.from_env(os.environ, K, (lambda: BSTOFL.Tf) if BSTOFL is not None else None, REPLAY or '')
TRS = os.environ.get('TRUST', '0'); SHS = os.environ.get('SHOLD', '0'); ACQS = os.environ.get('ACQ', '0')
SHW = os.environ.get('SHW', '0'); TRX = os.environ.get('TRX', '0'); TRI = os.environ.get('TRUST_IMPL', 'py')
KD = (float(K[0, 0]), float(K[0, 2]), float(K[1, 2]))


class TrustRsLive:
    """vpy.TrustRs (vcore trust.rs) behind the trust13d.Trust call shape (APP = the Rust vpy.AppModel)"""
    def __init__(self):
        self.r = vpy.TrustRs(TRS, SHS, ACQS, APPS, SHW, TRX, KD); self.xlog = None

    def set_pose(self, Rc, C):
        self.r.set_pose(np.ascontiguousarray(Rc, np.float64), (float(C[0]), float(C[1]), float(C[2])))

    def pre(self, trk, no, scs, rgb, Hm, fr):
        self.r.pre(trk, None if no is None else np.ascontiguousarray(no['mask'], np.uint8), None if scs is None else np.ascontiguousarray(scs, np.float32), np.ascontiguousarray(rgb), np.ascontiguousarray(Hm, np.float64))
        return no

    def post(self, trk, st, u, v, half, no, scs, rgb, fr):
        st, u, v, half, info = self.r.post(trk, st, u, v, half, None if no is None else np.ascontiguousarray(no['mask'], np.uint8), None if scs is None else np.ascontiguousarray(scs, np.float32), np.ascontiguousarray(rgb), APP)
        if self.xlog is not None:
            for e in self.r.events(): self.xlog[e] = self.xlog.get(e, 0) + 1
        return st, u, v, half, [int(x) if x.isdigit() else x for x in info]

    def learn_ok(self, trk):
        return self.r.learn_ok()


def mk_tr():
    if TRS == '0' and SHS == '0' and ACQS == '0': return None
    if TRI != 'py': return TrustRsLive()
    t = trust13.Trust(TRS, SHS, ACQS, APP, APPS, SHW, TRX, KD); t.tag = REPLAY   # T28: LORO weights key (REPLAY check only)
    return t
TR = mk_tr()
class _SmLog:   # T34: SM log file + the last line (row field smv)
    def __init__(self, p): self.f = open(p, 'w'); self.last = None
    def write(self, x): self.f.write(x); self.last = x
    def close(self): self.f.close()
SM = None; SMP = (OUT[:-len('.live.jsonl')] if OUT.endswith('.live.jsonl') else OUT) + '.sm'; NOSIMT = 0
if SMON and TRI == 'py':
    SM = smem34.StaticMem(K, TR); SM.log = _SmLog(SMP + '.jsonl'); print('T34 SM on: Ts', SM.ts, 'form', SM.form, 'tof', SM.tof, 'lk', SM.lk, flush=True)
elif SMON: raise SystemExit('SMEM needs TRUST_IMPL=py')
was_track_a = False; prev_path = ''
net = Runner(NETN); trk = vpy.Tracker(np.ascontiguousarray(K)); FX = fast_s.FixFast(FIX) if FAST_FIX == 1 else fix_g.Fix(FIX)
assert net.epi
Kn = K.astype(float).copy(); Kn[:2] *= NW / 360.0
out = open(OUT, 'w')
prev = None; nn = 0; pose_prev = None; floor_prev = None; simt_prev = None
HF, HS, HL = deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1), deque(maxlen=EC.LONG_CAP + 1)
seq = 0; lock_id = 0; was_track = False; still_base = 0; nproc = 0; nskip = 0; ndrop = 0
print('trk_live13d: started', NETN, FIX, 'APP', APPS, 'TRUST', TRS, 'ACQ', ACQS, 'SHOLD', SHS, 'SHW', SHW, 'TRX', TRX, 'impl', TRI, 'touch', TOUCH, BORDER, 'aim', AIM, PULL, 'vpy', vpy.__file__, 'FAST_FIX', FAST_FIX, 'FAST_NET', FAST_NET, 'threads', os.environ.get('VPY_THREADS'), 'port', REAL_PORT, flush=True)
MSF = os.environ.get('MSF') or None   # T26c: t26b v3 (live)
if MSF is not None:
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t26b'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t23')
    import msf26b as MS, prior23 as P23m
    assert MSF == 'pc' and not os.environ.get('MSF_SPLIT') and not os.environ.get('MSF_WT') and os.environ.get('MSF_W', '1') == '1', 'live: only t26b v3 (pc)'
    MSK = os.environ.get('MSF_MASK', '0') == '1'; MCAP = float(os.environ.get('MSF_CAP', '0.6')); MDIL = int(os.environ.get('MSF_DIL', '3'))
    MKER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MDIL + 1, 2 * MDIL + 1)) if MDIL > 0 else None
    MBOX = float(os.environ.get('MSF_BOX', '-1')); MBIG = float(os.environ.get('MSF_BIG', '0.02')); MTEX = float(os.environ.get('MSF_TEX', '0'))
    tonet = lambda m: (cv2.resize((np.asarray(m) > 0).astype(np.uint8) * 255, (NW, NH), interpolation=cv2.INTER_AREA) > 0)
    print('T26c MSF', MSF, 'mask', MSK, 'cap', MCAP, 'dil', MDIL, 'BOX', MBOX, 'BIG', MBIG, 'TEX', MTEX, flush=True)
EXB = EXL = None; sfg_prev = None; nraw = None; sf_info = None; t_sf = 0.0
if REPLAY:
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7q')
    import common as CMN
    _R9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t9/runs'; CMN.RUNS = _R9; _ldc = CMN.load; CMN.load = lambda t, runs=_R9: _ldc(t, runs)
    _z = np.load(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/res/rs_{REPLAY}.npz'); RSR = (_z['Rr_cv'], _z['Cr'])
    RPG = CMN.frames(REPLAY, 0, int(os.environ['F1MAX']) if os.environ.get('F1MAX') else None)
    q8 = lambda a: np.clip(np.rint(np.asarray(a, np.float32) * 255.0), 0, 255).astype(np.uint8)
    dq8 = lambda a: (a.astype(np.float32) / np.float32(255.0)).astype(np.float32)
    def dq8_full(light, m8):
        lt = np.zeros(m8.shape, np.float32); lt[m8 > 0] = dq8(q8(np.asarray(light, np.float32)[m8 > 0])); return lt
while True:
  if REPLAY:   # T26c check: recorded frame, offline steps (as t26b/trk_r26b.py REALSTEP=real)
    fr = next(RPG, None)
    if fr is None: break
    i_rp = fr['i']; rgb = cv2.cvtColor(fr['bgr'], cv2.COLOR_BGR2RGB); Rc, C, gap = fr['Rc'], fr['C'], fr['gap']
    Rw, Cw = RSR[0][i_rp], RSR[1][i_rp]; rel, stp = fr['rel'], fr['stp']
    if not gap: rel = Rw.T @ RSR[0][i_rp - 1]; stp = Rw.T @ (RSR[1][i_rp - 1] - Cw)
    normal = Rw.T @ np.array([0, 0, -1.0]); height = float(Cw[2])
    sim_t = fr['sim_t']; sent = i_rp; stamped = True; render_ns = recv_ns = 0; skipped = 0; qlen = 0; hd = None; od = (0.0, 0.0, 0.0); age = 0.0
  else:
    # drop requests
      try:
          while True:
              m, _ = rx.recvfrom(4096); d = json.loads(m)
              if d.get('drop') == lock_id and was_track:
                  still_base += trk.drops.get('net_still', 0)
                  trk = vpy.Tracker(np.ascontiguousarray(K)); was_track = False; ndrop += 1; TR = mk_tr()
                  if SM is not None: SM.TR = TR   # T34: memory kept, new trust object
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
      gap = pose_prev is None or simt_prev is None or sim_t is None or sim_t - simt_prev > 0.2
      if gap: rel, stp = np.eye(3), np.zeros(3)
      else:
          R0, C0 = pose_prev; rel = Rc.T @ R0; stp = Rc.T @ (C0 - C)
      normal = Rc.T @ np.array([0, 0, -1.0]); height = float(C[2])
      rgb = cv2.rotate(cv2.cvtColor(np.frombuffer(fr, np.uint8).reshape(H, W, 2), cv2.COLOR_YUV2RGB_UYVY), cv2.ROTATE_90_CLOCKWISE)
  t_proc = mono()
  bs_raw = None   # T40
  rel_sens = None if gap else rel   # T28: the sensors' camera step of this frame (offline fr['rel'])
  sm_ms = None; smv = None
  if SM is not None: SM.step(dict(gap=gap, rel=rel, stp=stp))   # T34 (sensors' step, before MSF; offline SM.step(fr))
  if MSF is not None:   # T26c: picture check of the sensors' step (t26b v3, same code as t26b/trk_r26b.py)
      ts0 = time.perf_counter(); rel_imu = rel
      sfg = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (NW, NH), interpolation=cv2.INTER_AREA).astype(np.float32)
      if EXB is not None:
          EXB = None if (gap or floor_prev is None) else P23m.warp(EXB, P23m.hom(rel_imu, stp, floor_prev[0], floor_prev[1], Kn))
      if EXL is not None:
          EXL = None if (gap or floor_prev is None) else P23m.warp(EXL, P23m.hom(rel_imu, stp, floor_prev[0], floor_prev[1], Kn))
      excl = None
      if MSK and EXB is not None:
          excl = (EXL if (MBOX >= 0 and EXL is not None) else EXB) > 0.5
          if MKER is not None: excl = cv2.dilate(excl.astype(np.uint8), MKER) > 0
      sst = 0; tex = -1.0
      if MTEX > 0: tex = MS.tex_frac(sfg, excl)
      if sfg_prev is not None and not gap and floor_prev is not None and MTEX > 0 and tex < MTEX: sst = 3   # too little unmasked texture -> sensors
      elif sfg_prev is not None and not gap and floor_prev is not None:
          rel, sfi = MS.refine_m(sfg_prev, sfg, rel, stp, floor_prev[0], floor_prev[1], Kn, excl, MCAP, MSF); sst = sfi['st']
      sfg_prev = sfg; t_sf = (time.perf_counter() - ts0) * 1000
      sf_info = [sst, 0.0 if excl is None else round(float(excl.mean()), 4), round(tex, 4)]
  small = cv2.resize(rgb, (NW, NH), interpolation=cv2.INTER_AREA)
  HF.append(small); HS.append(None if gap else (rel, stp)); HL.append((normal, height))
  no = None; tn = 0.0; scs = None
  if prev is not None and nn % 2 == 0:
      t0 = time.perf_counter(); past = mid = None
      if len(HF) >= 3 and HS[-1] is not None:
          _pv, _R1, _t1, _n1, _h1, past, mid = EC.history_pairs(list(HF), list(HS), list(HL))
      cvq = lambda q: None if q is None else (q[0], f64(q[1]), f64(q[2]), f64(q[3]), float(q[4]))
      s_, c1_ = vpy.epi_score(HF[-1], HF[-2], f64(rel), f64(stp), f64(floor_prev[0]), float(floor_prev[1]), f64(Kn), cvq(past), cvq(mid))
      ep = np.stack([np.log1p(s_) / 4, np.log1p(c1_) / 4], -1).astype(np.float32); CH[0] = ep
      if FAST_NET:
          no = fast_s.net_call(net, vpy, rgb, prev, HF[-1], HF[-2], rel, stp, floor_prev[0], floor_prev[1], K, ep)
      else:
          no = net(rgb, prev, rel, stp, floor_prev[0], floor_prev[1], K, None, None)
      tn = (time.perf_counter() - t0) * 1000
      if REPLAY and R8:   # check only: the offline net cache's rounding
          m8 = np.ascontiguousarray(no['mask'], np.uint8)
          no = {'mask': m8, 'light': dq8_full(no['light'], m8), 'q_lo': dq8(q8(no['q_lo'])), 'light_lo': dq8(q8(no['light_lo']))}
      if MSF is not None: nraw = np.asarray(no['mask']).copy()
      if TR is not None and TRI == 'py': TR.nraw_m = no['mask']   # T28: raw net mask (before the epi gate) -> frame noise unit
      _smraw = no['mask']   # T34
      bs_raw = no['mask']   # T40: raw net mask before the epi gate
      if FAST_FIX == 2:
          scs = (np.expm1(ep[..., 0] * 4.0) * np.minimum(np.expm1(ep[..., 1] * 4.0), 1.0)).astype(np.float32)
          if REPLAY and R8: scs = scs.astype(np.float16).astype(np.float32)
          mm, _nb, _nd = (trk.epi_gate(np.ascontiguousarray(no['mask'], np.uint8), np.ascontiguousarray(scs), 0.1) if TOUCH is None else trk.epi_gate(np.ascontiguousarray(no['mask'], np.uint8), np.ascontiguousarray(scs), 0.1, TOUCH, BORDER))
          no = dict(no); no['mask'] = mm
          if SM is not None:   # T34 static-object memory (as offline trk_r34)
              if sim_t is None: NOSIMT += 1
              else:
                  _ts = time.perf_counter()
                  if SM.tof and TOFL is not None:
                      TOFL.update((sim_t + TOF_LIMIT) if REPLAY else None); TR.Tf = TOFL.Tf; TR.K29 = K
                  SM.log.last = None
                  no, scs = SM.net(_smraw, no, scs, dict(gap=gap, sim_t=sim_t, normal=normal, height=height, Rc=Rc, C=C, i=sent), sent)
                  sm_ms = (time.perf_counter() - _ts) * 1000
                  if SM.log.last is not None: smv = json.loads(SM.log.last)['s']
      else:
          no = FX(no, ep, trk)
  nn += 1
  Hm = K @ (rel + np.outer(stp, normal) / max(height, 1e-6)) @ np.linalg.inv(K)
  app_info = None; app_learn = None; t_a = time.perf_counter()
  if APP is not None and no is not None and trk.tracking:
      mm, nj, nd = APP.gate(np.ascontiguousarray(no['mask'], np.uint8), np.ascontiguousarray(rgb), trk.object_mask, np.ascontiguousarray(Hm), float(trk.half), trk.vel)
      no = dict(no); no['mask'] = mm; app_info = [nj, nd]
  ta = (time.perf_counter() - t_a) * 1000
  t_t = time.perf_counter(); trs = None; tof_ms = None; _d9 = 0.0
  if EMO is not None and EMO.drop_next:   # T43: a rejected / ended lock -> the tracker drops it (a re-lock gets a new id)
      trk.force_drop('emo'); EMO.drop_next = False; was_track = False
  if FXA is not None and FXA.drop_next:   # T42: a rejected / banned candidate -> the tracker drops it (a re-lock gets a new id)
      trk.force_drop('fixate'); FXA.drop_next = False; was_track = False
  if TR is not None:
      TR.set_pose(Rc, C); TR.xlog = {}
      if TRI == 'py': TR.rel_now = rel_sens   # T28: camera turn for trust28._frame_ctx (fr=None live)
      if TRI == 'py' and TOFL is not None:   # T29: ToF rows + this frame's pose (fr=None live)
          _t9 = time.perf_counter(); TOFL.update((sim_t + TOF_LIMIT) if (REPLAY and sim_t is not None) else None); tof_ms = TOFL.ms
          TR.Tf = TOFL.Tf; TR.K29 = K; TR.fr29 = None if sim_t is None else dict(i=sent, sim_t=sim_t, Rc=Rc, C=C)
          _d9 = time.perf_counter() - _t9   # ToF row reading timed separately (tof_ms), not in tr_ms
      no = TR.pre(trk, no, scs, rgb, Hm, None)
  ttr = (time.perf_counter() - t_t - _d9) * 1000
  rn = None
  if no is not None:
      rn = {'mask': np.ascontiguousarray(no['mask'], np.uint8), 'light': np.ascontiguousarray(no['light'], np.float32),
            'q_lo': np.ascontiguousarray(no['q_lo'], np.float32), 'light_lo': np.ascontiguousarray(no['light_lo'], np.float32)}
  if FXA is not None and FXA.force_next is not None and not trk.tracking:   # T42: a confirmed spot whose lock had died -> forced acquire there
      trk.set_force(FXA.force_next[0], FXA.force_next[1], 24.0)
  t0 = time.perf_counter()
  st, u, v, sc, half = trk.update(np.ascontiguousarray(rgb), np.ascontiguousarray(Hm), (float(-normal[0]), float(-normal[1])), rn)
  tr = (time.perf_counter() - t0) * 1000
  if TR is not None:
      t_t = time.perf_counter()
      st, u, v, half, trs = TR.post(trk, st, u, v, half, no, scs, rgb, None)
      ttr += (time.perf_counter() - t_t) * 1000
  if MSF is not None and MSK:   # T26c: exclusion base for the next frame (past evidence only), as t26b/trk_r26b.py
      _b = tonet(nraw) if nraw is not None else (EXB > 0.5 if EXB is not None else np.zeros((NH, NW), bool)); nraw = None
      _lk = None
      if st == 'track' and trk.object_mask is not None: _lk = tonet(trk.object_mask); _b = _b | _lk
      elif TR is not None and getattr(TR, 'mem', None) is not None: _lk = tonet(TR.mem['mask']); _b = _b | _lk
      EXB = _b.astype(np.float32)
      if MBOX >= 0: EXL = MS.box_widen(_b, _lk, MBIG, MBOX).astype(np.float32)
  if SM is not None: SM.end(st, trk, TR)   # T34
  track = st == 'track'
  if track and not was_track: lock_id += 1
  was_track = track
  om = trk.object_mask; bb = None
  if APP is not None and no is not None:
      t_a = time.perf_counter()
      nl_ = track and (not was_track_a or trk.lock_path != prev_path)
      if TR is not None and track and not TR.learn_ok(trk):
          app_learn = 'untrusted'
          if nl_: APP.learn(np.ascontiguousarray(rgb), None, False, False)
      else:
          app_learn = APP.learn(np.ascontiguousarray(rgb), om if track else None, nl_, int(trk.misses) == 0)
      ta += (time.perf_counter() - t_a) * 1000
  was_track_a = track; prev_path = trk.lock_path if track else ''
  if track and TR is not None and getattr(TR, 'obs_now', False):
      st = 'observe'; track = False   # T17 CONF: low-confidence lock -> nav searches (output only, after learning)
  if TD is not None:   # T39 TURNDEF (output only): a lock born while turning >= HI deg/s is not followed until the turn is < LO
      TD.rate(rel_sens, sim_t, gap)
      if not TD.ok(track, lock_id) and track: st = 'defer'; track = False
  fx_req = None; fx_info = None; fx_ms = None
  if FXA is not None:   # T42 FIXATE (output + drop on reject): a candidate is hidden while the robot fixates it; confirmed -> reported
      _tf = time.perf_counter()
      FXA.C_now = C   # T42b foot spot (camera centre of this frame)
      _rep, _freq, fx_info = FXA.frame(sim_t, gap, rel_sens, track, lock_id, u, v, trk.object_mask if track else None, rgb, Hm, Rc, P, pix_dir, trk)
      if _freq and FXA.cand is not None:
          if FXA.cand['b_r0'] is None and track and hd is not None:
              _C0, _R0 = cam_pose(hd, 0.0, 0.0, 0.0, now=True); _d = pix_dir(_R0, np.array([u]), np.array([v]))[0]
              FXA.cand['b_r0'] = float(math.atan2(_d[1], _d[0]))
          if FXA.cand['b_r0'] is not None: fx_req = [FXA.cand['b_r0'], FXA.cand['key']]
      if FXA.trust_now and TR is not None and hasattr(TR, 'trusted'): TR.trusted = True   # confirmed by still-camera colour-edge motion
      if track and not _rep: st = 'fixate' if _freq else 'fxrej'; track = False
      fx_ms = (time.perf_counter() - _tf) * 1000
  bs_ms = None
  if BS is not None:   # T40 BSCORE (output only): a new lock is followed only once its birth score passes (<= 1 s pending)
      _tb = time.perf_counter()
      if BSTOFL is not None and BSTOFL is not TOFL and sim_t is not None: BSTOFL.update((sim_t + TOF_LIMIT) if REPLAY else None)
      _om = trk.object_mask if track else None; _bb = None
      if _om is not None and _om.any(): _ys, _xs = np.nonzero(_om); _bb = [int(_xs.min()), int(_ys.min()), int(_xs.max()), int(_ys.max())]
      if not BS.frame(sent, sim_t, gap, rel_sens, stp, normal, height, track, lock_id, u, v, _bb, trk.lock_path, trs, int(trk.hits),
                      bs_raw, scs if bs_raw is not None else None, Rc, C) and track: st = 'defer'; track = False
      bs_ms = (time.perf_counter() - _tb) * 1000
  em_ms = None
  if EMO is not None:   # T43 EMO (output + drop on reject / end); evidence on the tracker's own lock (was_track), past frames only
      _te = time.perf_counter(); _om = trk.object_mask if was_track else None; _bb = None
      if _om is not None and _om.any(): _ys, _xs = np.nonzero(_om); _bb = [int(_xs.min()), int(_ys.min()), int(_xs.max()), int(_ys.max())]
      if not EMO.frame(sent, sim_t, gap, rel_sens, stp, normal, height, rgb, was_track, lock_id, _om, _bb, u, v, Rc) and track: st = 'emo'; track = False
      em_ms = (time.perf_counter() - _te) * 1000
  if track and om is not None and om.any():
      ys, xs = np.nonzero(om); bb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
  b_r = None; hint = None; inimg = False; ua = None
  if track and hd is not None:
      C0_, R0_ = cam_pose(hd, 0.0, 0.0, 0.0, now=True)
      ua, va = u, v
      if AIM == 'bbox' and bb is not None:
          ua, va = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3]); hw = 0.5 * (bb[2] - bb[0])
          cl, cr = bb[0] <= 1, bb[2] >= 358
          if cl and not cr: ua -= PULL * hw
          elif cr and not cl: ua += PULL * hw
      d = pix_dir(R0_, np.array([ua]), np.array([va]))[0]; b_r = float(math.atan2(d[1], d[0]))
      inimg = bool(0 <= u < 360 and 0 <= v < 640)
      if HINT and bb is not None and bb[3] < 640 - 12:
          db = pix_dir(R0_, np.array([float(np.clip(u, bb[0], bb[2]))]), np.array([float(bb[3])]))[0]
          if db[2] < -0.02:
              Pf = C0_ + db * (C0_[2] / -db[2]); dd = float(np.hypot(Pf[0], Pf[1]))
              if dd < HINT_MAX: hint = [round(dd, 3), round(0.15 * dd, 3)]
  out_ns = mono(); seq += 1
  still_n = still_base + trk.drops.get('net_still', 0)
  msg = {'seq': seq, 'render_ns': render_ns, 'recv_ns': recv_ns, 'out_ns': out_ns, 'track': track, 'b_r': b_r, 'yaw_r': float(od[2]),
         'hint': hint, 'id': lock_id, 'still_n': still_n, 'inimg': inimg}
  if fx_req is not None: msg['fix'] = fx_req   # T42
  if not REPLAY: tx.sendto(json.dumps(msg).encode(), ('127.0.0.1', REAL_PORT))
  out.write(json.dumps(({'i': i_rp} if REPLAY else {}) | {'seq': seq, 'sent': sent, 'sim_t': sim_t, 'stamped': stamped, 'st': st, 'u': u, 'v': v, 'half': half, 'score': sc,
                        'misses': int(trk.misses), 'still': int(trk.still_frames), 'ntg': int(len(trk.tg_pts)), 'bb': bb, 'net': no is not None,
                        'rs_ms': round(tr + ta + ttr, 2), 'app_ms': round(ta, 2), 'tr_ms': round(ttr, 2), 'tof_ms': None if tof_ms is None else round(tof_ms, 2), 'tr': trs, 'x': (TR.xlog or None) if TR is not None else None, 'app': app_info, 'al': app_learn, 'net_ms': round(tn, 1), 'path': trk.lock_path, 'fx': None if FAST_FIX == 2 else FX.last, 'id': lock_id, 'b_r': b_r, 'hint': hint,
                        'yaw_r': float(od[2]), 'aim_u': ua, 'recv_ms': round((recv_ns - render_ns) / 1e6, 1), 'start_ms': round((t_proc - render_ns) / 1e6, 1),
                        'out_ms': round((out_ns - render_ns) / 1e6, 1), 'state_age_ms': round(age, 1), 'skipped': skipped, 'q': qlen,
                        'drops': trk.drops} | ({'fx42': fx_info, 'fx_ms': None if fx_ms is None else round(fx_ms, 2)} if FXA is not None else {}) | ({'bs_ms': None if bs_ms is None else round(bs_ms, 2)} if BS is not None else {}) | ({'em_ms': None if em_ms is None else round(em_ms, 2)} if EMO is not None else {}) | ({'sm_ms': None if sm_ms is None else round(sm_ms, 2), 'smv': smv} if SM is not None else {}) | ({'sf': sf_info, 'sf_ms': round(t_sf, 2)} if MSF is not None else {})) + '\n')
  prev = rgb; pose_prev = (Rc, C); floor_prev = (normal, height); simt_prev = sim_t
  nproc += 1
  if nproc % 300 == 0:
      out.flush(); print(nproc, 'frames, skipped', nskip, st, flush=True)
      if SM is not None: SM.log.f.flush(); json.dump(dict(n=SM.n, ev=SM.ev, ts=SM.ts, form=SM.form, nosimt=NOSIMT, partial=True), open(SMP + 'sum.json', 'w'))
out.close()
if EMO is not None: print('T43 EMO', os.environ['EMO'], EMO.close(), flush=True)
if FXA is not None: json.dump(FXA.summary(), open((OUT[:-len('.live.jsonl')] if OUT.endswith('.live.jsonl') else OUT) + '.fx42.json', 'w')); print('T42 FIXATE', os.environ['FIXATE'], FXA.n, flush=True)
if BS is not None: print('T40 BSCORE', os.environ['BSCORE'], BS.close(), flush=True)
if SM is not None: SM.close(); json.dump(dict(n=SM.n, ev=SM.ev, ts=SM.ts, form=SM.form, nosimt=NOSIMT), open(SMP + 'sum.json', 'w')); print('N34', SM.n, 'nosimt', NOSIMT, flush=True)
print('trk_live done: processed', nproc, 'skipped', nskip, 'drop requests', ndrop)
