"""diag45/pose45.py TAG: per-frame camera poses + case list for the T42 fixation diagnosis (design 055 diag45, offline).

Needs seg44/seg/TAG.seg44.npz (render44). Out diag45/out/TAG.pose45.npz:
  sim_t, Rt/Ct (TRUE camera pose, cv axes world-from-cam: x = image right (u), y = image down (v), z = forward; render44 spline at
  stamp - 6 ms), Re/Ce (EMULATED sensor pose, t19/realstep19 model: pose at t - (5 ms + N(0, 2 ms)), play AR(1) 0.2 deg tau 1 s on
  camera x/y + encoder rounding 0.088 deg, yaw bias 0.1 deg/s), wt/we (camera turn deg/s true/emulated), vb (body speed m/s),
  hull (projected target box hull area inside the image, px; occlusion reference), tspeed, still_s, dist (truth19), npx (seg mask px),
  valid (label rule L: moving >= 0.05 m/s, or still < 3 s after being seen moving >= 0.5 s in the 3 s before the stop).
Out diag45/out/TAG.cases45.json: cases
  real fixations (fx42.json recs, not 'banned'): kind 'fix', lab Tm/Ts/Tx/Th/F, online res/score/ev, lock points from live.jsonl
  synthetic standing windows: kind 'synT' (point inside the moving target mask, follows the mask), 'synS' (static colour-edge point
  outside the target, dilated 40 px). Each case: i0 (start frame), pts {frame: [u, v]} (full-res portrait px), fixed i-range.
Depth (metres along the optical axis) at the case start frame rendered separately: DEPTH=1 -> out/TAG.depth45.npz (90x160 f16 maps)."""
import sys, os, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/seg44')
import render44 as R4
tag = sys.argv[1]; OUT = f'{N}/diag45/out'; RUNS = f'{N}/t34/runs'
seed = int(tag.split('_s')[-1]); rng = np.random.default_rng(4500 + seed)
K = np.array([[434.55844123, 0, 179.5], [0, 434.55844123, 319.5], [0, 0, 1]])
mv = json.load(open(f'{N}/t34/mover_l_s{seed}.json'))
m, cid = R4.build(mv); d = mujoco.MjData(m)
Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); T = Z['sim_t']; n = len(T)
S = dict(np.load(f'{N}/seg44/seg/{tag}.seg44.npz'))
st, Str, Squ, Sjt = R4.reads(tag); mt, mx, my, myaw = R4.mover_track(tag)
OFF = -0.006
MCV = None


def pose_at(t):
    t = float(np.clip(t, st[0], st[-1]))
    q = Squ(t); q /= np.linalg.norm(q)
    d.qpos[:3] = Str(t); d.qpos[3:7] = q; d.qpos[7:21] = Sjt(t)
    mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
    Rm = d.cam_xmat[cid].reshape(3, 3).copy(); C = d.cam_xpos[cid].copy()
    Rcv = np.stack([Rm[:, 1], Rm[:, 0], -Rm[:, 2]], 1)   # portrait (ROT=3): u <-> +y_mj, v <-> +x_mj, forward = -z_mj
    return Rcv, C, Rm


Rt = np.zeros((n, 3, 3)); Ct = np.zeros((n, 3)); Re = np.zeros((n, 3, 3)); Ce = np.zeros((n, 3)); vb = np.zeros(n); hull = np.zeros(n)
a = np.exp(-0.06 / 1.0); play = np.zeros(2); ENC = np.radians(0.088); PLAY = np.radians(0.2); BIAS = np.radians(0.1)
img_poly = np.array([[0, 0], [359, 0], [359, 639], [0, 639]], np.float32)
for i in range(n):
    t = T[i] + OFF
    Rt[i], Ct[i], Rm = pose_at(t)
    p0 = Str(np.clip(t - 0.03, st[0], st[-1])); p1 = Str(np.clip(t + 0.03, st[0], st[-1])); vb[i] = np.hypot(*(p1 - p0)[:2]) / 0.06
    # projected target hull (portrait px), clipped to the image; NaN-free only if every corner is in front
    x, y, yw = np.interp(T[i], mt, mx), np.interp(T[i], mt, my), np.interp(T[i], mt, myaw)
    P = R4.corners(x, y, yw, mv['size']); dc = (P - Ct[i]) @ Rt[i]
    if (dc[:, 2] > 0.03).all():
        uv = (dc[:, :2] / dc[:, 2:3]) * K[0, 0] + K[:2, 2]
        h = cv2.convexHull(uv.astype(np.float32))
        try:
            ar, _ = cv2.intersectConvexConvex(h.reshape(-1, 2), img_poly)
        except cv2.error:
            ar = 0.0
        hull[i] = ar
    # emulated sensor pose
    de = 0.005 + rng.normal(0, 0.002)
    Rd, Cd, _ = pose_at(t - de)
    play = a * play + np.sqrt(1 - a * a) * rng.normal(0, PLAY, 2)
    e = np.r_[play + rng.uniform(-ENC / 2, ENC / 2, 2), 0.0]
    Rz = cv2.Rodrigues(np.array([0, 0, BIAS * (T[i] - T[0])]))[0]
    Re[i] = Rz @ Rd @ cv2.Rodrigues(e)[0]; Ce[i] = Cd


def turn(R):
    w = np.zeros(n); dt = np.r_[1.0, np.diff(T)]
    for i in range(1, n):
        w[i] = np.degrees(np.arccos(np.clip((np.trace(R[i].T @ R[i - 1]) - 1) / 2, -1, 1))) / max(dt[i], 1e-3)
    return w


wt, we = turn(Rt), turn(Re)
pok = S['pok']; npx = S['npx']; spd = Z['speed']; sts = Z['still_s']
# label rule L
mov = spd >= 0.05
valid = mov.copy()
for i in np.nonzero(~mov & (sts < 3.0))[0]:
    s0 = i - int(round(sts[i] / 0.06))
    lo = np.searchsorted(T, T[max(s0, 0)] - 3.0)
    valid[i] = int(((mov & (npx >= 40))[lo:max(s0, 0) + 1]).sum()) >= 8
np.savez_compressed(f'{OUT}/{tag}.pose45.npz', sim_t=T, Rt=Rt, Ct=Ct, Re=Re, Ce=Ce, wt=wt, we=we, vb=vb, hull=hull, tspeed=spd,
                    still_s=sts, dist=Z['dist'], npx=npx, valid=valid, pok=pok)

# ---------------- cases
def fidx(t): return int(np.clip(np.searchsorted(T, t - 1e-3), 0, n - 1))


def mask(i): return R4.mask_of(S, i)


rows = [json.loads(l) for l in open(f'{RUNS}/{tag}.live.jsonl')]; rows = [r for r in rows if r.get('sim_t') is not None]
fx = json.load(open(f'{RUNS}/{tag}.fx42.json'))
cases = []; infix = np.zeros(n, bool)
for rc in fx['recs']:
    if rc['res'] == 'banned': continue
    i0, i1 = fidx(rc['t0']), fidx(rc['t1']); infix[i0:i1 + 1] = True
    ids = {rc['id'], rc.get('lid', rc['id'])}
    pts = {}
    for r in rows:
        if r['sim_t'] < rc['t0'] - 1e-3 or r['sim_t'] > rc['t1'] + 4.0 + 1e-3: continue
        if r.get('id') in ids and r.get('u') is not None and r['st'] in ('fixate', 'fxrej', 'track', 'observe'):
            if r['sim_t'] > rc['t1'] + 1e-3 and r['st'] != 'track': continue
            pts[fidx(r['sim_t'])] = [float(r['u']), float(r['v']), float(r.get('half') or 6)]
    # label at the first lock point
    lab = 'F'; ilab = min(pts) if pts else i0; dpx = None
    if pts:
        u, v = pts[ilab][:2]
        if npx[ilab] >= 40 and pok[ilab]:
            mk = mask(ilab)
            dtm = cv2.distanceTransform((~mk).astype(np.uint8), cv2.DIST_L2, 3)
            ui, vi = int(np.clip(round(u), 0, 359)), int(np.clip(round(v), 0, 639))
            inside = 0 <= u < 360 and 0 <= v < 640
            dpx = float(dtm[vi, ui]) if inside else 999.0
            if dpx <= 25: lab = ('Tm' if mov[ilab] else ('Ts' if valid[ilab] else 'Tx'))
        elif pok[ilab] and np.isfinite(S['pb'][ilab]).all():
            x0, y0, x1, y1 = S['pb'][ilab]
            if x0 - 10 <= u <= x1 + 10 and y0 - 10 <= v <= y1 + 10 and hull[ilab] > 0: lab = 'Th'
        if not pok[ilab]: lab = 'U'
    cases.append(dict(kind='fix', key=rc.get('key'), id=rc['id'], t0=rc['t0'], t1=rc['t1'], i0=i0, i1=i1, ilab=ilab, lab=lab, dpx=dpx,
                      res=rc['res'], score=rc.get('score'), ev=rc.get('ev'), alive_n=rc.get('alive_n'), relock=rc.get('relock'),
                      pts={str(k): v for k, v in pts.items()}))

HALVES = [float(p[2]) for c in cases if c['kind'] == 'fix' and c['lab'] == 'F' for p in list(c['pts'].values())[:1]] or [22.0]
# synthetic standing windows: body still, >= 4 frames with emulated turn < 20 deg/s within 1.6 s, target moving and visible
cand = []
for i in range(n - 30):
    if not pok[i] or vb[i] > 0.05: continue
    j = fidx(T[i] + 1.6)
    if int((we[i:j + 1] < 20).sum()) < 4 or we[i] >= 20: continue
    cand.append(i)
syn = []; last = -1e9
for i in cand:
    if T[i] - last < 2.0: continue
    syn.append(i); last = T[i]
synt = []; last = -1e9
for i in cand:   # target windows chosen separately: standing AND target moving + visible at the start
    if T[i] - last < 2.0 or not (spd[i] > 0.1 and npx[i] >= 40): continue
    synt.append(i); last = T[i]
nT = nS = 0
sS = set(rng.choice(syn, size=min(len(syn), 50), replace=False).tolist()) if syn else set()
for i in sorted(set(synt) | sS):
    j1 = fidx(T[i] + 4.0)
    if i in synt:
        mk0 = mask(i); ys, xs = np.nonzero(mk0); k = rng.integers(len(xs)); off = np.array([xs[k] - xs.mean(), ys[k] - ys.mean()])
        pts = {}
        for f in range(max(0, fidx(T[i] - 4.0)), j1 + 1):
            if npx[f] < 40 or not pok[f]: continue
            mk = mask(f); ys, xs = np.nonzero(mk); p = np.array([xs.mean(), ys.mean()]) + off
            dd = (xs - p[0]) ** 2 + (ys - p[1]) ** 2; q = int(np.argmin(dd)); pts[str(f)] = [float(xs[q]), float(ys[q]), float(np.sqrt(len(xs) / np.pi))]
        cases.append(dict(kind='synT', i0=int(i), t0=float(T[i]), infix=bool(infix[i]), lab='Tm', pts=pts, rfull=True)); nT += 1
    if i not in sS: continue
    # stationary colour-edge points outside the target
    img = cv2.imread(f'{RUNS}/{tag}_frames/{i:06d}.jpg').astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3); g = np.sqrt((gx * gx + gy * gy).max(-1)) / 8
    excl = cv2.dilate(mask(i).astype(np.uint8), np.ones((81, 81), np.uint8)) > 0 if npx[i] > 0 else np.zeros((640, 360), bool)
    ok = (g > max(8.0, np.percentile(g, 90))) & ~excl; ok[:16] = ok[-16:] = False; ok[:, :16] = ok[:, -16:] = False
    ys, xs = np.nonzero(ok)
    for _ in range(1 if len(xs) else 0):
        k = rng.integers(len(xs))
        cases.append(dict(kind='synS', i0=int(i), t0=float(T[i]), infix=bool(infix[i]), lab='S', rfull=False, pts={str(i): [float(xs[k]), float(ys[k]), float(rng.choice(HALVES))]})); nS += 1
json.dump(dict(tag=tag, cases=cases), open(f'{OUT}/{tag}.cases45.json', 'w'))
from collections import Counter
print(tag, 'fix', Counter((c['lab'], c['res']) for c in cases if c['kind'] == 'fix'), 'synwin', len(syn), 'synTwin', len(synt), 'synT', nT, 'synS', nS, flush=True)
