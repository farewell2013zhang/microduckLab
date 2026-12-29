"""vmh_live.py RUN_JSONL STAMPS OUT [EVERY_S=0.72]: step G camera Manhattan heading LIVE (design 054 17.35, 2026-11-29).
Sidecar to the twin: reads the head camera (port 7901, as log_cam2.py), every EVERY_S one frame; its render sim time from
the twin's CAM_STAMP_LOG (STAMPS: "port sent_count render_count sim_t wall"); the head pose (twin LOG_TOF "head":
ToF/camera quat in the trunk, gravity in the trunk, trunk height) interpolated at that time from RUN_JSONL as it is
written. Long straight edges below the horizon (vmh.py: HoughLinesP on long Canny edges, >= FLEN px, <= MAXR m,
>= 0.15 m) projected to the floor with yaw 0 -> 4-theta length-weighted sums in the TRUNK frame, appended to OUT as
"sim_t s4 c4 w" (what vnav-twin CAM_MH_LIVE reads; no truth used: pose = head attitude only, position 0, yaw 0).
Frames are never saved (CAM_SAVE=dir saves them for checks).
FLOOR_OUT=file (design 054 17.43, camera floor): per sampled frame also the on-board net's floor (motion_net Bb, 90x160
portrait, frame before = same frame), per column (every 4th px) bottom-up the floor run -> ground segment in the TRUNK
frame from the first floor pixel to the first non-floor pixel (or FLOOR_R 1.5 m), cut at the nearest ToF obstacle / missing-floor point
of the logged row within +-4 deg (same head, same view; g12/vfloor.py: removes most near false floor) and 5 cm short of
its end; rows "sim_t n ax ay bx by ..." (vnav-twin CAM_FLOOR_LIVE)."""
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
HT, HD, HZ = [], [], []  # head pose rows: sim_t, head, ToF obstacle points (trunk frame)
THING = os.environ.get('FLOOR_THING', '0') == '1'   # 17.45: append "m x y ..." thing points to each floor row
FLOOR = os.environ.get('FLOOR_OUT'); FLOOR_R = float(os.environ.get('FLOOR_R', '1.5'))
if FLOOR:
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/vision-sim')
    import torch
    from motion_net import Runner, inputs
    torch.set_num_threads(1)
    NET = Runner(os.environ.get('FLOOR_NET', 'Bb'))
    fout = open(FLOOR, 'a')


def floor_segs(im, head, zh, zd=()):
    """ground segments seen as floor (trunk frame, yaw 0): per column the ground points of the floor run (ray meets the
    floor plane at P = C + t d; pix_dir is not unit length, so the range is |P - C| horizontally - review 17.43), from
    the first floor pixel to the first non-floor pixel or FLOOR_R; cut at the nearest ToF obstacle (zh) or missing-
    floor (zd) point within +-4 deg of the segment's direction, then 5 cm short of the end"""
    h_, w_ = NET.meta['h'], NET.meta['w']
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    a = cv2.resize(rgb, (w_, h_), interpolation=cv2.INTER_AREA)
    with torch.no_grad():
        outs = NET.net(inputs(a, a, np.ones((h_, w_), bool), NET.flow))
    p = torch.softmax(outs[0], 1)[0].numpy() / NET.cw[:, None, None]
    cls = cv2.resize(p.argmax(0).astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    C, Rw = cam_pose(head, 0.0, 0.0, 0.0, now=True)
    Hh, Ww = cls.shape
    vs = np.arange(Hh - 1, -1, -1, dtype=float)
    Z = np.array(list(zh) + list(zd), float).reshape(-1, 2)
    zaz = np.arctan2(Z[:, 1] - C[1], Z[:, 0] - C[0]) if len(Z) else np.zeros(0)
    zr = np.hypot(Z[:, 0] - C[0], Z[:, 1] - C[1]) if len(Z) else np.zeros(0)
    segs = []; things = []
    for u in range(2, Ww, 4):
        d = pix_dir(Rw, np.full(len(vs), float(u)), vs)
        below = d[:, 2] < -0.02
        t = np.where(below, C[2] / np.maximum(-d[:, 2], 1e-6), np.nan)
        P = C[None, :2] + t[:, None] * d[:, :2]
        rng_ = np.where(below, np.hypot(P[:, 0] - C[0], P[:, 1] - C[1]), np.inf)
        col = cls[vs.astype(int), u]
        i0_ = None; i1_ = None
        for i in range(len(vs)):
            if not below[i] or rng_[i] > FLOOR_R:
                break
            c = col[i]
            if c == 4 and i0_ is None:   # own body at the bottom
                continue
            if c != 2:
                if i0_ is not None: i1_ = i
                break
            if i0_ is None:
                i0_ = i
            i1_ = None
            last = i
        if i0_ is None:
            continue
        a0 = P[i0_]
        if i1_ is not None:
            a1 = P[i1_]              # first non-floor pixel's ground point (the boundary)
        else:
            a1 = P[last]             # floor ran to FLOOR_R / the horizon
        v = a1 - a0; L = float(np.hypot(*v))
        if L < 0.05:
            continue
        v = v / L
        az = math.atan2(a1[1] - C[1], a1[0] - C[0])
        r_end = float(np.hypot(a1[0] - C[0], a1[1] - C[1]))
        r_cam = r_end
        if len(zaz):
            m = np.abs((zaz - az + np.pi) % (2 * np.pi) - np.pi) <= np.radians(4)
            if m.any():
                r_end = min(r_end, float(zr[m].min()))
        # thing point (17.45): the floor run ended at a still / moving thing pixel - its foot on the floor; not when a
        # ToF point in the same direction is nearer (the ToF saw something first: the camera end may be behind it)
        if i1_ is not None and col[i1_] in (1, 3) and r_cam <= FLOOR_R and r_end >= r_cam - 0.05:
            things.append((float(a1[0]), float(a1[1])))
        r0 = float(np.hypot(a0[0] - C[0], a0[1] - C[1]))
        L = min(L, max(0.0, r_end - r0)) - 0.05
        if L <= 0.05:
            continue
        b = a0 + v * L
        segs.append((float(a0[0]), float(a0[1]), float(b[0]), float(b[1])))
    return segs, things
ST = {}                  # (port, sent count) -> render sim time


def poll():
    for l in run.lines():
        if b'"head"' not in l: continue
        r = json.loads(l)
        t = r.get('sim_t0', r.get('sim_t'))   # sim_t0: sim time next to the head state (twin after review 2026-11-29)
        if t is None or 'head' not in r: continue
        HT.append(t); HD.append(r['head']); tz = r.get('tofz') or {}; HZ.append((tz.get('zh', []), tz.get('zd', [])))
        if len(HT) > 400: del HT[:200]; del HD[:200]; del HZ[:200]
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
out = open(OUT, 'a'); us = []; uf = []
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
            if FLOOR:
                t2 = time.time()
                kz = min(max(bisect.bisect_left(HT, st), 0), len(HT) - 1)
                sg, th = floor_segs(im, hd, *HZ[kz])
                uf.append(time.time() - t2)
                fout.write(f'{st:.3f} {len(sg)}' + ''.join(f' {a:.3f} {b:.3f} {c:.3f} {d:.3f}' for a, b, c, d in sg)
                           + (f' {len(th)}' + ''.join(f' {a:.3f} {b:.3f}' for a, b in th) if THING else '') + '\n'); fout.flush()
            n += 1
        pend = keep[-5:]
except (EOFError, OSError, socket.timeout):
    pass
print('vmh_live', n, 'frames,', f'{1000 * np.mean(us):.1f} ms/frame' if us else '', f'floor {1000 * np.mean(uf):.1f} ms/frame' if uf else '')
