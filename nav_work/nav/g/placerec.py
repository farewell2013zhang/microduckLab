# placerec.py SEED [OUT_PREFIX]: offline step G place recognition on the stored camera frames (stepG_cam/sSEED,
# truth from nav/mc_sSEED_L1.jsonl by wall time).
# Nodes every 2 m of true travel; keyframes of a node = its first frame + every frame whose heading differs >= 30 deg
# from all kept ones. Query: each keyframe of node c against all keyframes of nodes j <= c-3 (global: no position
# prior, harder than the robot's case). ORB 1000 + ratio 0.8 + essential matrix RANSAC (known K); score = inliers.
# Truth: a pair is "same place" when the cameras are < 1.0 m apart and headings differ < 30 deg; "near" when
# < 1.5 m and < 45 deg (accepting it is not counted wrong). Writes OUT_PREFIX.pairs.npz with every scored pair.
import sys, json, time, math, numpy as np, cv2
seed = int(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else f'g_s{seed}'
CAM = f'/Users/samsung-pc/MicroduckLab/vision-sim/data/stepG_cam/s{seed}'
NAV = '/private/tmp/claude-502/-Users-samsung-pc-MicroduckLab/f76b1733-92d5-450d-b524-2eb5435ad915/scratchpad/nav'
F = 180 / math.tan(math.radians(22.5)); K = np.array([[F, 0, 180], [0, F, 320], [0, 0, 1.0]])
R = [json.loads(l) for l in open(f'{NAV}/mc_s{seed}_L1.jsonl') if l.startswith('{"d_odom')]
wall = np.array([r['wall'] for r in R])
idx = [l.split() for l in open(f'{CAM}/index.txt')]
fr = []
for n, w in idx:
    k = int(np.argmin(abs(wall - float(w))))
    if abs(wall[k] - float(w)) < 0.2:
        fr.append((n, R[k]['truth']))
# nodes and keyframes on the true path
nodes, travel, last, cur = [], 0.0, None, None
for n, t in fr:
    if last is not None:
        travel += math.hypot(t[0] - last[0], t[1] - last[1])
    last = t
    if cur is None or travel >= 2.0 * len(nodes):
        cur = []; nodes.append(cur)
    if all(abs((t[2] - k[1][2] + math.pi) % (2 * math.pi) - math.pi) >= math.radians(30) for k in cur):
        cur.append((n, t))
orb = cv2.ORB_create(1000)
feat, tex = {}, []
for ni, kf in enumerate(nodes):
    for n, t in kf:
        g = cv2.imread(f'{CAM}/{n}.jpg', cv2.IMREAD_GRAYSCALE)
        t0 = time.perf_counter(); kp, de = orb.detectAndCompute(g, None); tex.append(time.perf_counter() - t0)
        feat[n] = (np.float32([p.pt for p in kp]), de, ni, t)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
def score(a, b):
    pa, da, _, _ = feat[a]; pb, db, _, _ = feat[b]
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return 0, None
    m = bf.match(da, db)  # mutual best (one-to-one)
    if len(m) < 8:
        return 0, None
    p1 = pa[[x.queryIdx for x in m]]; p2 = pb[[x.trainIdx for x in m]]
    E, ok = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return 0, None
    ni, Rr, tt, ok2 = cv2.recoverPose(E, p1, p2, K, mask=ok)
    o = ok2.ravel() > 0
    # spread: distinct 40 px cells the inliers cover, in the poorer of the two images (a fan onto one point = 1)
    sp = min(len(set(map(tuple, (p1[o] // 40).astype(int)))), len(set(map(tuple, (p2[o] // 40).astype(int)))))
    rv = cv2.Rodrigues(Rr)[0].ravel()
    yaw = float(np.linalg.norm(rv)) * (1 if rv[1] < 0 else -1)  # rotation about the camera's (image) vertical
    return int(sp), yaw
# view overlap truth: floor/wall cells (5 cm) a 45 deg view sees within 3 m, walls stop the rays (true map)
T_ = np.load('/Users/samsung-pc/MicroduckLab/vision-sim/debug/design_053/truth_map.npz')
occ, tr, tx0, ty0 = T_['occ'].astype(bool), float(T_['res']), float(T_['x0']), float(T_['y0'])
def view(t):
    cells = set()
    for a in np.radians(np.linspace(-22.5, 22.5, 31)):
        h = t[2] + a
        for r in np.arange(0.4, 3.0, 0.03):
            x, y = t[0] + r * math.cos(h), t[1] + r * math.sin(h)
            i, jj = int((x - tx0) / tr), int((y - ty0) / tr)
            cells.add((int(x // 0.05), int(y // 0.05)))
            if not (0 <= jj < occ.shape[0] and 0 <= i < occ.shape[1]) or occ[jj, i]:
                break
    return cells
VW = {n: view(v[3]) for n, v in feat.items()}
def overlap(a, b):
    A, B = VW[a], VW[b]
    return len(A & B) / max(1, min(len(A), len(B)))
rows, tpair = [], []
for c in range(3, len(nodes)):
    for qa, qt in nodes[c]:
        for j in range(0, c - 2):
            for ka, kt in nodes[j]:
                t0 = time.perf_counter(); s, yaw = score(qa, ka); tpair.append(time.perf_counter() - t0)
                d = math.hypot(qt[0] - kt[0], qt[1] - kt[1]); dy = (qt[2] - kt[2] + math.pi) % (2 * math.pi) - math.pi
                rows.append((c, int(qa), j, int(ka), s, np.nan if yaw is None else yaw, d, dy, overlap(qa, ka)))
P = np.array(rows, float)
np.savez(out + '.pairs.npz', P=P, nodes=len(nodes), kf=sum(len(k) for k in nodes))
print(f's{seed}: frames {len(fr)}, nodes {len(nodes)}, keyframes {sum(len(k) for k in nodes)}, pairs {len(P)}, '
      f'ORB ms median {1e3*np.median(tex):.1f}, pair ms median {1e3*np.median(tpair):.2f}')
