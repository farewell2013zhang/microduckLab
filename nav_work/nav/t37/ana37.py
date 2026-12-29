"""t37/ana37.py: design 055 T37 - offline breakdown of ALL c3m3 (c3c) wrong-lock frames on the twin (12 tuning recs). No new runs.

Per tracked frame (trk = st 'track', on/vis from t28/sc frames_TAG_rp_c3c_v19.npz, W = trk & ~on) the script records:
  vis reason   : visible | behind (target centre behind the camera) | outview (in front, projected outside the image) |
                 occluded (projected in the image, < 40 visible truth px) | unknown (v19 cannot-tell)
  birth route  : kind of the lock's first tracked row (segl29 logic: tr[3] if str ('chain' = ACQ force) else path[:3]: net/mem/swi/coa)
  start        : born wrong (the lock episode had no on-target frame before this wrong segment) | slid (it had)
  surface      : MuJoCo ray cast of the lock pixel through the apartment scene (robot geoms excluded; truth camera pose t19/res/rs_TAG
                 Rt_cv/Ct): floor (floor_*, rug_*) / wall (w*, wall_*) / furniture (other static geoms, dock, landmarks) / prop
                 (obj_*, ball_* free bodies at their start pose) / mirror / none; edge flag: the 3x3 grid over the lock box (+6 px)
                 hits more than one of floor/wall/furniture/prop, or depths on the same non-floor surface differ > 35 %
  near target  : lock pixel within 40 px of the truth box (target in view) or ray hit within 0.5 m (floor distance) of the target centre
  chain        : raw net false blob under the lock (diag33 logic: 8-conn >= 64 px, no px within target outline + 8 px, chained by 9 px
                 overlap) at the latest net frame <= i; chain length (net frames) -> long chain >= 23
  support      : raw net mask px inside the lock box dilated 9 px (latest net frame <= i); 'anyblob' = any raw blob >= 64 px in frame
  hold         : row tr == ['hold']
  turn         : camera turn rate deg/s (Rt_cv, mean over i-2..i+2), at birth of the lock
  seen         : seconds since the target was last visible (truth)
Writes t37/res/fr37_TAG.npz (per frame arrays) + res/seg37.json (wrong segments)."""
import sys, os, json, glob, numpy as np, cv2, mujoco
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t37/res'
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
SCENE = '/Users/samsung-pc/MicroduckLab/repos/microduck_rl/src/mjlab_microduck/robot/microduck/scene_apartment.xml'
FPX = 180 / np.tan(np.radians(22.5)); CX, CY = 179.5, 319.5
K8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); K9 = np.ones((9, 9), np.uint8)
M = mujoco.MjModel.from_xml_path(SCENE); D = mujoco.MjData(M); mujoco.mj_forward(M, D)
GG = np.array([1, 1, 0, 0, 0, 0], np.uint8)   # scene geoms are group 0; robot geoms groups 2/3
SURF = ['none', 'floor', 'wall', 'furniture', 'prop', 'mirror']


def gcat(g):
    if g < 0: return 0
    nm = mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
    if nm.startswith('floor') or nm.startswith('rug'): return 1
    if nm.startswith('wall') or (nm.startswith('w') and len(nm) <= 6 and nm[1:2] in 'ABCFG'): return 2
    if nm == 'bth_mirror': return 5
    if nm.startswith('obj_') or nm.startswith('ball_'): return 4
    return 3
GC = np.array([gcat(g) for g in range(M.ngeom)] + [0])
gid = np.zeros(1, np.int32)


def ray(C, R, u, v):
    d = R @ np.array([(u - CX) / FPX, (v - CY) / FPX, 1.0]); d /= np.linalg.norm(d)
    t = mujoco.mj_ray(M, D, C, d, GG, 1, -1, gid)
    if t < 0: return 0, np.inf, None
    return int(GC[gid[0]]), t, C + t * d


def net_frames(tag, n):
    for f in sorted(glob.glob(f'{N}/t19/cache_real/{tag}.c*.npz')):
        z = np.load(f)
        for j in range(int(z['n'])):
            i = int(z[f'i_{j}'])
            if i >= n: continue
            sh = tuple(z[f'shape_{j}'])
            yield i, np.unpackbits(z[f'mask_{j}'])[:int(np.prod(sh))].reshape(sh).astype(np.uint8)


def one(tag):
    rows = [json.loads(l) for l in open(f'{N}/t29/out/{tag}.trk_rp_c3c.jsonl')]
    sc = np.load(f'{N}/t28/sc/frames_{tag}_rp_c3c_v19.npz'); trk, on, vis = sc['trk'].astype(bool), sc['on'].astype(bool), sc['vis'].astype(bool)
    n = len(trk); Z = {k: v[:n] for k, v in np.load(f'{N}/t19/truth/{tag}.truth19.npz').items()}
    rs = np.load(f'{N}/t19/res/rs_{tag}.npz'); R_ = rs['Rt_cv'][:n]; C_ = rs['Ct'][:n]
    U = np.array([r['u'] if r.get('u') is not None else np.nan for r in rows[:n]]); V = np.array([r['v'] if r.get('v') is not None else np.nan for r in rows[:n]])
    # vis reason
    unk = (Z['inview'] > 0) & (Z['amb'] > 0)
    vr = np.where(vis, 0, np.where(unk, 4, np.where(Z['front'] <= 0, 1, np.where(Z['inview'] <= 0, 2, 3))))   # 0 vis 1 behind 2 outview 3 occl 4 unk
    # turn rate deg/s
    ang = np.zeros(n)
    for i in range(1, n): ang[i] = np.degrees(np.arccos(np.clip((np.trace(R_[i].T @ R_[i - 1]) - 1) / 2, -1, 1)))
    dt = np.r_[1 / 15, np.diff(Z['sim_t'])]; rate = ang / np.maximum(dt, 1e-3); rate = np.convolve(rate, np.ones(5) / 5, 'same')
    # seconds since target last visible
    seen = np.full(n, 1e9); last = None
    for i in range(n):
        if vis[i]: last = Z['sim_t'][i]
        if last is not None: seen[i] = Z['sim_t'][i] - last
    # lock episodes and birth route
    lid = np.full(n, -1); kind = np.array([''] * n, dtype=object); ep = np.full(n, -1); onbefore = np.zeros(n, bool); birth = np.full(n, -1)
    cur = None; e = -1; had = False; k_ = ''; b0 = -1
    for i in range(n):
        r = rows[i]
        if not trk[i]: cur = None; continue
        if r.get('id') != cur:
            cur = r.get('id'); e += 1; had = False; b0 = i
            t = r.get('tr'); k_ = t[3] if isinstance(t, list) and len(t) > 3 and isinstance(t[3], str) else str(r.get('path', ''))[:3]
        lid[i] = cur; ep[i] = e; kind[i] = k_; birth[i] = b0; onbefore[i] = had
        if on[i]: had = True
    hold = np.array([r.get('tr') == ['hold'] for r in rows[:n]])
    # net pass: false blob chains, lock chain id, support, anyblob
    chain = np.full(n, -1); clen = {}; sup = np.zeros(n); anyb = np.zeros(n, bool); netf = np.zeros(n, bool); prev = []; nid = 0
    lc_net = {}; sup_net = {}; any_net = {}
    for i, m in net_frames(tag, n):
        netf[i] = True; sh = m.shape
        poly = None; P = Z['uvn'][i]; P = P[~np.isnan(P[:, 0])]
        if Z['inview'][i] > 0 and len(P) >= 3:
            poly = np.zeros(sh, np.uint8); cv2.fillConvexPoly(poly, np.round(cv2.convexHull(P.astype(np.float32))).astype(np.int32), 1); poly = cv2.dilate(poly, K8)
        nb, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8); cur_ = []
        any_net[i] = bool((st[1:, cv2.CC_STAT_AREA] >= 64).any()) if nb > 1 else False
        lu = lv = None
        if trk[i] and np.isfinite(U[i]): lu, lv = int(round(U[i])), int(round(V[i]))
        for b in range(1, nb):
            if st[b, cv2.CC_STAT_AREA] < 64: continue
            bl = lab == b
            if poly is not None and poly[bl].any(): continue
            d = cv2.dilate(bl.astype(np.uint8), K9) > 0; best = None
            for (pd, pc, pid) in prev:
                if (pd & d).any() and (best is None or pc > best[0]): best = (pc, pid)
            if best is None: c, cid = 1, nid; nid += 1
            else: c, cid = best[0] + 1, best[1]
            cur_.append((d, c, cid)); clen[cid] = max(clen.get(cid, 0), c)
            if lu is not None and 0 <= lv < sh[0] and 0 <= lu < sh[1] and d[lv, lu]: lc_net[i] = cid
        prev = cur_
        if lu is not None:
            bb = rows[i].get('bb') or [lu, lv, lu, lv]
            x0, y0, x1, y1 = max(0, bb[0] - 9), max(0, bb[1] - 9), min(sh[1], bb[2] + 10), min(sh[0], bb[3] + 10)
            sup_net[i] = float(m[y0:y1, x0:x1].sum())
    nl = np.array(sorted(any_net)); kk = np.searchsorted(nl, np.arange(n), side='right') - 1
    for i in range(n):
        if kk[i] < 0: continue
        j = int(nl[kk[i]]); anyb[i] = any_net[j]
        if trk[i]: chain[i] = lc_net.get(j, -1); sup[i] = sup_net.get(j, 0.0)
    chl = np.array([clen.get(int(c), 0) if c >= 0 else 0 for c in chain])
    # ray cast for tracked frames
    surf = np.zeros(n, np.int8); edge = np.zeros(n, bool); hitd = np.full(n, np.nan); near = np.zeros(n, bool); wd = np.full(n, np.nan)
    for i in np.nonzero(trk & np.isfinite(U))[0]:
        C, R = C_[i], R_[i]; c0, t0, p0 = ray(C, R, U[i], V[i]); surf[i] = c0; hitd[i] = t0
        bb = rows[i].get('bb') or [U[i], V[i], U[i], V[i]]
        cs = set(); ds = []
        for uu in np.linspace(bb[0] - 6, bb[2] + 6, 3):
            for vv in np.linspace(bb[1] - 6, bb[3] + 6, 3):
                c, t, _ = ray(C, R, uu, vv)
                if c in (1, 2, 3, 4): cs.add(c)
                if np.isfinite(t) and c in (2, 3, 4) and c == c0: ds.append(t)
        edge[i] = len(cs) > 1 or (len(ds) > 1 and max(ds) > 1.35 * min(ds))   # mixed surfaces, or a depth jump on a non-floor surface
        if p0 is not None: wd[i] = np.hypot(p0[0] - Z['mx'][i], p0[1] - Z['my'][i])
        pxd = np.inf
        if Z['inview'][i] > 0 and np.isfinite(Z['x0'][i]):
            pxd = np.hypot(max(Z['x0'][i] - U[i], 0, U[i] - Z['x1'][i]), max(Z['y0'][i] - V[i], 0, V[i] - Z['y1'][i]))
        near[i] = (pxd < 40) or (np.isfinite(wd[i]) and wd[i] < 0.5)
    np.savez(f'{O}/fr37_{tag}.npz', trk=trk, on=on, vis=vis, vr=vr, rate=rate, seen=seen, lid=lid, kind=kind.astype(str), ep=ep, birth=birth,
             onbefore=onbefore, hold=hold, chain=chain, chl=chl, sup=sup, anyb=anyb, netf=netf, surf=surf, edge=edge, hitd=hitd, near=near, wd=wd,
             speed=Z['speed'], sim_t=Z['sim_t'], U=U, V=V)
    print(tag, n, 'trk', int(trk.sum()), 'W', int((trk & ~on).sum()), flush=True)


if __name__ == '__main__':
    for t in (sys.argv[1].split(',') if len(sys.argv) > 1 else TAGS): one(t)
