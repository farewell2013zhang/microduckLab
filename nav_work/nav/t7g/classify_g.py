"""t7g/classify_g.py TAG MODE: design 055 T7g - classify the tracker's wrong-lock frames (runs/TAG.trk_MODE.jsonl, the same
'on' / 'wrong' as t7/score.py) by
  what: the lock pixel's ray (true camera pose as t7/truth.py) cast into the apartment model (MuJoCo mj_ray, the mover is
        not in the model): floor / wall / furniture / still_obj (obj_*, ball_*); overridden by: near_mover (lock within
        60 px of the box's projected bbox or its floor hit within 0.5 m of the mover: shadow / adjacent floor / edge),
        own_body (floor hit within 0.15 m of the trunk), off_image (lock point outside the picture); flag at_edge (lock
        point within 12 px of the picture's border);
  cam:  turn (true camera yaw rate >= 20 deg/s) / walk (trunk >= 0.03 m/s) / quiet;
  why:  net (the tracker matched a net blob this net frame: misses == 0) / coast (no net blob: misses > 0);
  onset of each wrong run (runs joined over <= 3 frames as score.py): slide (on the mover the frame before) or the
        lock path that started it (net@ acquisition, switch@, coast@ switch while unmeasured), and for acquisitions
        the blob's epi score / net p(moving) from t7g/dump (if present).
Out: t7g/cls_TAG_MODE.json + printed shares."""
import sys, os, json, glob, numpy as np, cv2, mujoco
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from load import load, robotd_at, RUNS
from cam import cam_pose, pix_dir
from truth import box_mask

tag, mode = sys.argv[1], sys.argv[2]
OUT = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7g'
D = load(tag); R, T, F = D['R'], D['T'], D['F']
sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
Z = np.load(f'{RUNS}/{tag}.truth.npz')
K = [json.loads(l) for l in open(f'{RUNS}/{tag}.trk_{mode}.jsonl')]
n = len(K); Z = {k: v[:n] for k, v in Z.items()}; t = Z['sim_t']
trk = np.array([k['st'] == 'track' for k in K])
u = np.array([k['u'] if k['u'] is not None else np.nan for k in K]); v = np.array([k['v'] if k['v'] is not None else np.nan for k in K])
vis = (Z['inview'] > 0) & (Z['npx'] >= 40)
inbb = (u >= Z['x0'] - 10) & (u <= Z['x1'] + 10) & (v >= Z['y0'] - 10) & (v <= Z['y1'] + 10)
near = np.zeros(n, bool); NEAR = 25
for i in np.nonzero(trk & (Z['npx'] > 0))[0]:
    m = box_mask(cv2.imread(F['path'][i]))
    x0, x1 = int(max(0, u[i] - NEAR)), int(min(360, u[i] + NEAR + 1)); y0, y1 = int(max(0, v[i] - NEAR)), int(min(640, v[i] + NEAR + 1))
    near[i] = m[y0:y1, x0:x1].any() and (u[i] >= Z['x0'][i] - 60) and (u[i] <= Z['x1'][i] + 60) and (v[i] >= Z['y0'][i] - 60) and (v[i] <= Z['y1'][i] + 60)
on = trk & np.where(Z['npx'] > 0, near, inbb)
wrong = trk & ~on
fps = 1 / np.median(np.diff(t))

# true camera pose per frame (as truth.py)
S = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
st = T['st']; tr = T['trunk']
tx = np.interp(t, st, tr[:, 0]); ty = np.interp(t, st, tr[:, 1]); tw = np.interp(t, st, T['yaw'])
tsp = np.hypot(np.gradient(tx, t), np.gradient(ty, t))
tsp = np.convolve(tsp, np.ones(5) / 5, 'same')
cyr = np.degrees(np.abs(np.gradient(np.unwrap(Z['cyaw']), t)))
cyr = np.convolve(cyr, np.ones(3) / 3, 'same')
cam = np.where(cyr >= 20, 'turn', np.where(tsp >= 0.03, 'walk', 'quiet'))

M = mujoco.MjModel.from_xml_path('/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/apartment.xml')
Md = mujoco.MjData(M); mujoco.mj_forward(M, Md)
gname = [mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_GEOM, g) or '' for g in range(M.ngeom)]


def surface(nm):
    if nm.startswith(('floor', 'stair', 'rug')): return 'floor'
    if nm.startswith(('wall', 'lm_')) or (len(nm) > 1 and nm[0] == 'w' and nm[1].isupper()): return 'wall'
    if nm.startswith(('obj_', 'ball_')): return 'still_obj'
    return 'furniture'


rows = []
gid = np.zeros(1, np.int32)
for i in np.nonzero(wrong)[0]:
    k = K[i]
    hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, tx[i], ty[i], tw[i], now=True)
    off = not (0 <= u[i] < 360 and 0 <= v[i] < 640)
    edge = (not off) and (u[i] < 12 or u[i] > 347 or v[i] < 12 or v[i] > 627)
    d = pix_dir(Rwc, np.array([u[i]]), np.array([v[i]]))[0]; d = d / np.linalg.norm(d)
    dist = mujoco.mj_ray(M, Md, C.astype(np.float64), d.astype(np.float64), None, 1, -1, gid)
    nm = gname[gid[0]] if dist >= 0 else 'none'
    what = surface(nm) if dist >= 0 else 'none'
    P = C + d * dist if dist >= 0 else None
    near_px = np.isfinite(Z['x0'][i]) and (Z['x0'][i] - 60 <= u[i] <= Z['x1'][i] + 60) and (Z['y0'][i] - 60 <= v[i] <= Z['y1'][i] + 60) and Z['front'][i] > 0
    near_w = P is not None and np.hypot(P[0] - Z['mx'][i], P[1] - Z['my'][i]) < 0.5
    own = P is not None and what == 'floor' and np.hypot(P[0] - tx[i], P[1] - ty[i]) < 0.15
    cls = 'off_image' if off else ('near_mover' if (near_px or near_w) else ('own_body' if own else what))
    rows.append(dict(i=int(i), cls=cls, surf=what, geom=nm, edge=bool(edge), cam=str(cam[i]), why='net' if k['misses'] == 0 else 'coast',
                     vis=bool(vis[i]), mov=bool(Z['speed'][i] > 0.1), hitd=float(dist)))


def runs(b, merge=0):
    out = []; i = 0
    while i < len(b):
        if b[i]:
            j = i
            while j < len(b) and b[j]: j += 1
            if out and i - out[-1][1] <= merge: out[-1] = (out[-1][0], j)
            else: out.append((i, j))
            i = j
        else: i += 1
    return out


# epi / p(moving) at the acquired blob, from the dump (net frame <= i)
dumps = sorted(glob.glob(f'{OUT}/dump/{tag}{mode.split("Be7f")[-1]}_c*.npz'))
NI = {}
for p in dumps:
    z = np.load(p)
    for j, ii in enumerate(z['i']): NI[int(ii)] = (p, j)
cache = {}


def net_at(i):
    while i >= 0 and i not in NI: i -= 1
    if i < 0: return None
    p, j = NI[i]
    if p not in cache: cache.clear(); cache[p] = np.load(p)
    z = cache[p]
    return np.unpackbits(z['mask'][j])[:640 * 360].reshape(640, 360).astype(bool), z['q'][j].astype(np.float32), z['epi'][j].astype(np.float32)


def blob_stats(i, uu, vv):
    r = net_at(i)
    if r is None: return None
    mk, q, ep = r
    nl, lab = cv2.connectedComponents(mk.astype(np.uint8), connectivity=8)
    x, y = int(np.clip(uu, 0, 359)), int(np.clip(vv, 0, 639))
    l = lab[y, x]
    if l == 0:
        ys, xs = np.nonzero(lab)
        if not len(xs): return None
        j = np.argmin((xs - x) ** 2 + (ys - y) ** 2); l = lab[ys[j], xs[j]]
    bm = lab == l
    sm = cv2.resize(bm.astype(np.uint8), (q.shape[1], q.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if not sm.any(): sm[min(int(y * q.shape[0] / 640), q.shape[0] - 1), min(int(x * q.shape[1] / 360), q.shape[1] - 1)] = True
    s = np.expm1(ep[..., 0] * 4); c = np.expm1(ep[..., 1] * 4)
    return dict(area=int(bm.sum()), q=float(q[sm].mean()), epi_s=float(s[sm].mean()), epi_s90=float(np.percentile(s[sm], 90)),
                epi_c=float(c[sm].mean()), epi_sc=float((s * np.minimum(c, 1))[sm].mean()))


ons = []
for a, b in runs(wrong, merge=3):
    pa = K[a - 1]['path'] if a else ''
    onset = 'slide' if a and on[a - 1] else (K[a]['path'].split('@')[0] if K[a]['path'] != pa or not trk[a - 1] else 'cont')
    bs = blob_stats(a, u[a], v[a]) if onset in ('net', 'switch', 'coast') and NI else None
    ons.append(dict(i=int(a), dur=float((b - a) / fps), onset=onset, cls=next((r['cls'] for r in rows if r['i'] == a), None), blob=bs))
# good acquisitions (lock path change into an 'on' frame) for the epi comparison
good = []
for i in range(1, n):
    if trk[i] and on[i] and (not trk[i - 1] or K[i]['path'] != K[i - 1]['path']) and NI:
        bs = blob_stats(i, u[i], v[i])
        if bs: good.append(dict(i=i, onset=K[i]['path'].split('@')[0], blob=bs))

tot = len(rows)
def share(key):
    c = {}
    for r in rows: c[r[key]] = c.get(r[key], 0) + 1
    return {k: round(100 * x / max(tot, 1), 1) for k, x in sorted(c.items(), key=lambda z: -z[1])}
res = dict(tag=tag, mode=mode, wrong_s=tot / fps, track_s=float(trk.sum() / fps), wrong_share=float(tot / max(trk.sum(), 1)),
           by_cls=share('cls'), by_surf=share('surf'), by_cam=share('cam'), by_why=share('why'), edge_pct=round(100 * np.mean([r['edge'] for r in rows]), 1) if rows else 0,
           vis_pct=round(100 * np.mean([r['vis'] for r in rows]), 1) if rows else 0,
           cam_time_share={c: round(float(np.mean(cam == c)) * 100, 1) for c in ('turn', 'walk', 'quiet')},
           onset_time={}, rows=rows, onsets=ons, good=good)
for o in ons:
    res['onset_time'][o['onset']] = res['onset_time'].get(o['onset'], 0) + o['dur']
res['onset_time'] = {k: round(100 * x / max(sum(res['onset_time'].values()), 1e-9), 1) for k, x in res['onset_time'].items()}
xt = {}
for r in rows:
    key = (r['cls'], r['why']); xt[key] = xt.get(key, 0) + 1
res['cls_why'] = {f'{a}/{b}': round(100 * c / tot, 1) for (a, b), c in sorted(xt.items(), key=lambda z: -z[1])}
json.dump(res, open(f'{OUT}/cls_{tag}_{mode}.json', 'w'), indent=0)
print(tag, mode, {k: v for k, v in res.items() if k not in ('rows', 'onsets', 'good')})
for nm, L in (('wrong-acq', [o['blob'] for o in ons if o['blob'] and o['onset'] == 'net']), ('good-acq', [g['blob'] for g in good if g['onset'] == 'net'])):
    if L: print(nm, len(L), {k: np.round(np.percentile([b[k] for b in L], [25, 50, 75]), 3).tolist() for k in ('q', 'epi_s', 'epi_s90', 'epi_c', 'epi_sc', 'area')})
