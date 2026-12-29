"""vmh_live.py RUN_JSONL STAMPS OUT [EVERY_S=0.72]: step G camera Manhattan heading LIVE (design 054 17.35, 2026-11-29).
Sidecar to the twin: reads the head camera (port 7901, as log_cam2.py), every EVERY_S one frame; its render sim time from
the twin's CAM_STAMP_LOG (STAMPS: "port sent_count render_count sim_t wall"); the head pose (twin LOG_TOF "head":
ToF/camera quat in the trunk, gravity in the trunk, trunk height) interpolated at that time from RUN_JSONL as it is
written. Long straight edges below the horizon (vmh.py: HoughLinesP on long Canny edges, >= FLEN px, <= MAXR m,
>= 0.15 m) projected to the floor with yaw 0 -> 4-theta length-weighted sums in the TRUNK frame, appended to OUT as
"sim_t s4 c4 w" (what vnav-twin CAM_MH_LIVE reads; no truth used: pose = head attitude only, position 0, yaw 0).
Frames are never saved (CAM_SAVE=dir saves them for checks)."""
import os, sys, json, math, socket, struct, time, bisect
import numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from cam import cam_pose, pix_dir

RUN, STAMPS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
EVERY = float(sys.argv[4]) if len(sys.argv) > 4 else 0.72
FLEN = int(os.environ.get('FLEN', '40')); MAXR = float(os.environ.get('MAXR', '3.0')); MINLEN = 20
SAVE = os.environ.get('CAM_SAVE')
W, H = 640, 360


def edges(im):  # = g7/con2.py edges()
    sm = cv2.GaussianBlur(cv2.medianBlur(im, 5), (5, 5), 0)
    e = cv2.Canny(cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY), 20, 60)
    L = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32); L[..., 1:] -= 128
    for c in (1, 2):
        e |= cv2.Canny(np.clip(L[..., c] * 2 + 128, 0, 255).astype(np.uint8), 20, 60)
    n, lb, st, _ = cv2.connectedComponentsWithStats((e > 0).astype(np.uint8), connectivity=8)
    long_ = np.zeros(n, bool); long_[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= MINLEN
    return long_[lb]


def sums(im, head):
    C, Rw = cam_pose(head, 0.0, 0.0, 0.0, now=True)
    E = edges(im).astype(np.uint8) * 255
    L = cv2.HoughLinesP(E, 1, np.pi / 360, 30, minLineLength=FLEN, maxLineGap=4)
    c4 = s4 = wt = 0.0
    if L is not None:
        for x1, y1, x2, y2 in L[:, 0]:
            d = pix_dir(Rw, np.array([x1, x2], float), np.array([y1, y2], float))
            if (d[:, 2] > -0.03).any(): continue
            P = C + d * (C[2] / -d[:, 2])[:, None]
            if np.hypot(*(P[:, :2] - C[:2]).T).max() > MAXR: continue
            v = P[1, :2] - P[0, :2]; ln = float(np.hypot(*v))
            if ln < 0.15: continue
            a = math.atan2(v[1], v[0]); c4 += ln * math.cos(4 * a); s4 += ln * math.sin(4 * a); wt += ln
    return s4, c4, wt


class Tail:
    """read the new complete lines of a growing file"""
    def __init__(s, path): s.path, s.f, s.buf = path, None, b''

    def lines(s):
        if s.f is None:
            if not os.path.exists(s.path): return []
            s.f = open(s.path, 'rb')
        s.buf += s.f.read()
        *done, s.buf = s.buf.split(b'\n')
        return done


def recv(sk, k):
    b = bytearray()
    while len(b) < k:
        c = sk.recv(k - len(b))
        if not c: raise EOFError
        b += c
    return bytes(b)


run, stl = Tail(RUN), Tail(STAMPS)
HT, HD = [], []          # head pose rows: sim_t, head
ST = {}                  # (port, sent count) -> render sim time


def poll():
    for l in run.lines():
        if b'"head"' not in l: continue
        r = json.loads(l)
        t = r.get('sim_t0', r.get('sim_t'))   # sim_t0: sim time next to the head state (twin after review 2026-11-29)
        if t is None or 'head' not in r: continue
        HT.append(t); HD.append(r['head'])
        if len(HT) > 400: del HT[:200]; del HD[:200]
    for l in stl.lines():
        p = l.split()
        if len(p) >= 4: ST[(int(p[0]), int(p[1]))] = float(p[3])


def head_at(t):
    k = bisect.bisect_left(HT, t)
    if k == 0 or k >= len(HT): return None
    a, b = HD[k - 1], HD[k]; f = (t - HT[k - 1]) / max(HT[k] - HT[k - 1], 1e-6)
    qa, qb = np.array(a['now_quat']), np.array(b['now_quat'])
    if qa @ qb < 0: qb = -qb
    q = qa + f * (qb - qa); q /= np.linalg.norm(q)
    return {'now_quat': list(q), 'now_grav': list(np.array(a['now_grav']) * (1 - f) + np.array(b['now_grav']) * f),
            'now_h': a['now_h'] * (1 - f) + b['now_h'] * f,
            'tof_pos': list(np.array(a['tof_pos']) * (1 - f) + np.array(b['tof_pos']) * f)}


sk = None
for _ in range(60):
    try:
        sk = socket.create_connection(("127.0.0.1", 7901), timeout=30); break
    except OSError:
        time.sleep(1)
port = sk.getsockname()[1]; got = -1; t_next = 0.0; n = 0; pend = []
out = open(OUT, 'a'); us = []
if SAVE: os.makedirs(SAVE, exist_ok=True)
try:
    while True:
        fr = recv(sk, struct.unpack("<I", recv(sk, 4))[0]); got += 1
        now = time.time()
        if now >= t_next:
            t_next = now + EVERY
            bgr = cv2.rotate(cv2.cvtColor(np.frombuffer(fr, np.uint8).reshape(H, W, 2), cv2.COLOR_YUV2BGR_UYVY), cv2.ROTATE_90_CLOCKWISE)
            pend.append((got, bgr, now))
        poll()
        keep = []
        for g, im, t0 in pend:
            st = ST.get((port, g))
            hd = head_at(st) if st is not None else None
            if hd is None:
                if time.time() - t0 < 2.0: keep.append((g, im, t0))
                continue
            t1 = time.time(); s4, c4, w = sums(im, hd); us.append(time.time() - t1)
            if SAVE: cv2.imwrite(f'{SAVE}/{n:05d}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if w > 0:
                out.write(f'{st:.3f} {s4:.4f} {c4:.4f} {w:.4f}\n'); out.flush()
            n += 1
        pend = keep[-5:]
except (EOFError, OSError, socket.timeout):
    pass
print('vmh_live', n, 'frames,', f'{1000 * np.mean(us):.1f} ms/frame' if us else '')
