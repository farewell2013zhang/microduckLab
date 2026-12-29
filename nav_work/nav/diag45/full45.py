"""diag45/full45.py TAG: question D - full-frame mover search while the robot stands (design 055 diag45, offline).

Windows: every real fixation (cases 'fix') and every synthetic standing window (unique start frames of 'synT' / 'synS' cases).
Window start ws = first frame >= i0 with emulated camera turn < 20 deg/s; frames up to ws + 3 s, frames with turn >= 20 skipped,
window ends early when the body walks (body speed > 0.08 m/s).
Per standing frame k with a standing frame k-3 (lag 0.18 s):
  registration IMU-free: ECC homography (grey half res, identity start, 40 its) prev -> now;
  colour-edge normal displacement s = -dI/|g| on edge pixels (strongest-channel Sobel > max(4, 0.3 p90)); 8 px tiles (16 at full res)
  move if |median s| > max(0.35 s_px, 2.5 x global median |s|) with >= 4 edge px per tile (x scale).
Accumulated over the first L s of the window (L = 0.5 / 1 / 1.6 / 3): mover tile = moved >= 2 times and >= half of its tests;
regions = 8-connected mover tiles, >= 2 tiles. DA = all regions (absolute); DR = regions whose rel43b relative test (REL_SET, emulated
pose buffer, region mask at the last frame) says 'move'.
Truth: target visible & moving = seg mask >= 40 px and speed > 0.1 m/s in >= half of the used frames; found = a region with >= 2 tiles
in the target mask (dilated 8 px) at the region's frame; false mover = region with no pixel in the target mask dilated 16 px; near
= depth at region centre < 0.6 m (depth45 map at the case start). Candidate (fix cases): disk at the first lock point; rejected =
no region touches the candidate disk while >= 1 region exists elsewhere.
Out out/TAG.full45.jsonl (per window x res x L) ; prints a summary."""
import sys, os, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
for p in (f'{N}/seg44', f'{N}/t43', f'{N}/t43b'): sys.path.insert(0, p)
import render44 as R4, rel43b as RL
cv2.setNumThreads(1)
tag = sys.argv[1]; OUT = f'{N}/diag45/out'; RUNS = f'{N}/t34/runs'
ONLY = os.environ.get('ONLY'); RES = [int(x) for x in os.environ.get('FRES', '1,2').split(',')]
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
Z = np.load(f'{OUT}/{tag}.pose45.npz'); T = Z['sim_t']; n = len(T)
S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
CS = json.load(open(f'{OUT}/{tag}.cases45.json'))['cases']
DZ = np.load(f'{OUT}/{tag}.depth45.npz'); DEP = dict(zip(DZ['idx'].tolist(), DZ['dep']))
RPS = dict(RL.RP); RPS.update(RL.REL_SET)
LS = (0.5, 1.0, 1.6, 3.0); LAG = 3


def fidx(t): return int(np.clip(np.searchsorted(T, t - 1e-3), 0, n - 1))


def img(i, cache):
    if i not in cache:
        cache[i] = cv2.cvtColor(cv2.imread(f'{RUNS}/{tag}_frames/{i:06d}.jpg'), cv2.COLOR_BGR2RGB)
        if len(cache) > 120: cache.pop(next(iter(cache)))
    return cache[i]


def register(a, b):
    """ECC homography mapping half-res grey b (prev) onto a (now); returns 3x3 for warpPerspective(b, H) in half-res px or None"""
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32); gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    W = np.eye(3, dtype=np.float32)
    try:
        _, W = cv2.findTransformECC(ga, gb, W, cv2.MOTION_HOMOGRAPHY, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4), None, 3)
    except cv2.error:
        return None
    return np.linalg.inv(W.astype(np.float64))


def tile_motion(c, pc, Hh, s):
    """c, pc float32 RGB at scale s; Hh maps pc -> c at that scale. -> (moved bool tiles, tested bool tiles, med |s| tiles)"""
    Hd, Wd = c.shape[:2]
    wp = cv2.warpPerspective(pc, Hh, (Wd, Hd), flags=cv2.INTER_LINEAR, borderValue=(-1.0, -1.0, -1.0))
    val = cv2.erode((wp[..., 0] >= 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3) / 8.0; gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    m2 = gx * gx + gy * gy; ch = m2.argmax(-1)[..., None]
    mag = np.sqrt(np.take_along_axis(m2, ch, -1)[..., 0])
    dI = np.take_along_axis(c - wp, ch, -1)[..., 0]
    edge = (mag > max(4.0, 0.3 * float(np.percentile(mag, 90)))) & val
    sn = np.clip(-dI / np.maximum(mag, 1e-3), -4.0 * s, 4.0 * s)
    if edge.sum() < 50: return None
    sig = float(np.median(np.abs(sn[edge]))); tm = max(0.35 * s, 2.5 * sig)
    ts = 8 * s; th, tw = Hd // ts, Wd // ts
    E = edge[:th * ts, :tw * ts].reshape(th, ts, tw, ts); A = np.abs(sn)[:th * ts, :tw * ts].reshape(th, ts, tw, ts)
    cnt = E.sum((1, 3)); tested = cnt >= 4 * s
    Am = np.where(E, A, np.nan).transpose(0, 2, 1, 3).reshape(th, tw, -1)
    with np.errstate(all='ignore'):
        med = np.nanmedian(np.where(tested[..., None], Am, np.nan), axis=-1)
    moved = tested & (np.nan_to_num(med) > tm)
    return moved, tested


def regions(mv, ts):
    nl, lab, stt, _ = cv2.connectedComponentsWithStats(mv.astype(np.uint8), connectivity=8)
    return [(lab == j) for j in range(1, nl) if stt[j, cv2.CC_STAT_AREA] >= 2]


def windows():
    W = []; seen = set()
    for ci, c in enumerate(CS):
        if c['kind'] == 'fix':
            pts = {int(k): v for k, v in c['pts'].items()}
            p0 = pts[min(pts)] if pts else None
            W.append(dict(ci=ci, kind='fix', lab=c['lab'], res=c['res'], i0=c['i0'], cand=p0))
        elif c['i0'] not in seen:
            seen.add(c['i0']); W.append(dict(ci=ci, kind='syn', lab=c['lab'], i0=c['i0'], cand=None))
    return W


def run(w, cache):
    i0 = w['i0']; ws = next((k for k in range(i0, min(n, i0 + 40)) if Z['we'][k] < 20), None)
    if ws is None: return []
    fr = []; walk = 0
    for k in range(ws, n):
        if T[k] - T[ws] > 3.0 + 1e-6: break
        walk = walk + 1 if Z['vb'][k] > 0.08 else 0
        if walk >= 5: break
        if Z['we'][k] < 20: fr.append(k)
    st = set(fr); pairs = [k for k in fr if (k - LAG) in st]
    out = []
    dep = DEP.get(i0)
    for s in RES:
        ts = 8 * s; th, tw = (640 * s // 2) // ts, (360 * s // 2) // ts
        mvc = np.zeros((th, tw)); tsc = np.zeros((th, tw)); per = []; tms = []
        for k in pairs:
            a = img(k, cache); b = img(k - LAG, cache)
            t_a = time.perf_counter()
            ah = cv2.resize(a, (180, 320), interpolation=cv2.INTER_AREA); bh = cv2.resize(b, (180, 320), interpolation=cv2.INTER_AREA)
            H = register(ah, bh)
            if H is None: per.append((k, None)); continue
            if s == 1: r = tile_motion(ah.astype(np.float32), bh.astype(np.float32), H, 1)
            else:
                Sm = np.diag([2.0, 2.0, 1.0]); r = tile_motion(a.astype(np.float32), b.astype(np.float32), Sm @ H @ np.linalg.inv(Sm), 2)
            tms.append((time.perf_counter() - t_a) * 1000)
            per.append((k, r))
        for L in LS:
            use = [(k, r) for k, r in per if T[k] - T[ws] <= L + 1e-6 and r is not None]
            if not use: continue
            if T[fr[-1]] - T[ws] < L - 0.15 and L > LS[0]: avail = False
            else: avail = True
            mvc = sum(r[0].astype(int) for _, r in use); tsc = sum(r[1].astype(int) for _, r in use)
            mv = (mvc >= 2) & (mvc * 2 >= np.maximum(tsc, 1))
            regs = regions(mv, ts); kl = use[-1][0]
            # truth
            used = [k for k, _ in use]
            vis = np.array([Z['npx'][k] >= 40 and Z['tspeed'][k] >= 0.05 for k in used])
            tgt = bool(vis.mean() >= 0.5)
            mk = R4.mask_of(S, kl) if Z['npx'][kl] > 0 else np.zeros((640, 360), bool)
            def totile(m, dil):
                m2 = cv2.dilate(m.astype(np.uint8), np.ones((2 * dil + 1, 2 * dil + 1), np.uint8)) if dil else m.astype(np.uint8)
                m2 = cv2.resize(m2, (360 * s // 2, 640 * s // 2), interpolation=cv2.INTER_NEAREST)[:th * ts, :tw * ts]
                return m2.reshape(th, ts, tw, ts).max((1, 3)) > 0
            mt8, mt16 = totile(mk, 8), totile(mk, 16)
            info = []
            for rg in regions(mv, ts):
                ys, xs = np.nonzero(rg); cy, cx = (ys.mean() + 0.5) * ts * 2 / s, (xs.mean() + 0.5) * ts * 2 / s
                dz = float(dep[int(np.clip(cy / 4, 0, 159)), int(np.clip(cx / 4, 0, 89))]) if dep is not None else None
                hit = int((rg & mt8).sum()); fal = not (rg & mt16).any()
                info.append(dict(nt=int(rg.sum()), cx=round(cx), cy=round(cy), hit=hit, false=bool(fal), dz=None if dz is None else round(dz, 2), rg=rg))
            # relative filter (half res only; rel43b buffer over the used frames, emulated pose)
            if s == 1 and info:
                E = RL.RelMotion(K); last = None
                for k in range(max(ws, kl - 16), kl + 1):
                    gap = last is None
                    rel = None if gap else Z['Re'][k].T @ Z['Re'][k - 1]; stp = None if gap else Z['Re'][k].T @ (Z['Ce'][k - 1] - Z['Ce'][k])
                    E.push(img(k, cache), T[k], gap, rel, stp)
                    if k < kl: E.commit()
                    last = k
                nr = Z['Re'][kl].T @ np.array([0, 0, -1.0])
                for q in info:
                    om = cv2.resize(q['rg'].astype(np.uint8), (tw * ts, th * ts), interpolation=cv2.INTER_NEAREST)
                    om = np.pad(om, ((0, 320 - om.shape[0]), (0, 180 - om.shape[1])))
                    ys, xs = np.nonzero(om); fd = E.foot_depth(2 * xs.mean(), 2 * ys.max(), nr, Z['Ce'][kl][2]) if ys.max() < 318 else None
                    zmin = max(0.25, 0.7 * fd) if fd is not None else 0.5
                    vr, why = RL.verdict_rel(E.evidence_rel(om > 0, zmin, RPS), fd, RPS); q['rel'] = vr; q['rw'] = why
            cand_rej = None; cand_hit = None
            if w['cand'] is not None:
                cm = np.zeros((640, 360), np.uint8); cv2.circle(cm, (int(np.clip(w['cand'][0], -50, 410)), int(np.clip(w['cand'][1], -50, 690))), int(max(6, w['cand'][2])), 1, -1)
                ct = totile(cm > 0, 0)
                cand_hit = any((q['rg'] & ct).any() for q in info)
                cand_rej = (not cand_hit) and len(info) > 0
                cand_hit_r = any((q['rg'] & ct).any() for q in info if q.get('rel') == 'move')
                n_r = sum(q.get('rel') == 'move' for q in info)
            for q in info: q.pop('rg')
            row = dict(ci=w['ci'], kind=w['kind'], lab=w['lab'], res=w.get('res'), i0=i0, ws=ws, kl=kl, s=s, L=L, avail=avail, npairs=len(use),
                       tgt=tgt, dist=round(float(np.median(Z['dist'][used])), 2), npx=int(np.median(Z['npx'][used])), regs=info,
                       found=any(q['hit'] >= 2 for q in info), found_r=any(q['hit'] >= 2 and q.get('rel') == 'move' for q in info),
                       ms=round(float(np.median(tms)), 1) if tms else None)
            if w['cand'] is not None:
                row.update(cand_hit=cand_hit, cand_rej=cand_rej, cand_rej_r=(not cand_hit_r) and n_r > 0 if s == 1 else None)
            out.append(row)
    return out


t_s = time.time(); cache = {}; W = windows()
if ONLY: W = [w for w in W if str(w['ci']) in ONLY.split(',')]
nr = 0
with open(f'{OUT}/{tag}.full45.jsonl' + ('.dev' if ONLY else ''), 'w') as f:
    for w in W:
        for r in run(w, cache): f.write(json.dumps(r) + '\n'); nr += 1
print(tag, 'windows', len(W), 'rows', nr, f'{time.time() - t_s:.0f}s', flush=True)
