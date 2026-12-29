"""reloc.py MAPSEED QTAG: step F live relocalisation (design 054 17.27, 2026-11-28).
Map = the GV4 explore run of MAPSEED (g/gx4_sMAPSEED.jsonl, its final SLAM nodes, stepG_cam4/sMAPSEED); every spin
of it is stored with its camera landmarks (lm.spin_marks, CAMYAW=1), its ToF cloud (tofver.clouds, centred on the
spin's odometry centre) and its MAP-frame transform from the final SLAM node nearest to the spin centre
(map = R(pose_n.th - odom_n.th) (p - odom_n.xy) + pose_n.xy; no truth). Cached in f/map_sMAPSEED.pkl.
Query = the one spin in run QTAG (g/gx4_sQTAG.jsonl + stepG_cam4/sQTAG; the spin found from ODOMETRY, no truth).
Match (unchanged 17.25 rules): lm2.match2 -> camera votes >= 2 and >= 1.5 x second; tofver.search from that
hypothesis, f = min of both directions with the overlap rule (OVL 1, OVF 0.5); accept f >= 0.8; best by f + 0.02 cam.
Prints and appends to f/reloc.jsonl: the robot's map pose at the LAST row of QTAG (MCL_INIT for the NAV run) or
unknown; for scoring only: the truth there, mapped into the map frame with the map run's h2w (least-squares fit of
final node poses to truth, as eval_explore.py; written to g/gx4_sMAPSEED.h2w)."""
import sys, os, json, math, time, pickle, numpy as np
MY = sys.argv[1:]
os.environ.update(GDATA='4', CAMYAW='1', OVL='1', OVF='0.5')
__file__ = os.path.realpath(__file__); _here = os.path.dirname(__file__)
sys.argv = ['tofver.py']; os.chdir(os.path.join(_here, '..', 'g8c'))  # tofver reads lm2_pairs.npz at import (unused here)
exec(open(os.path.join(_here, 'tofver.py')).read().split('\nrows = []')[0])
_l2 = open(os.path.join(_here, 'lm2.py')).read().split('\nrows = []')[0]
exec('\n'.join(l for l in _l2.split('\n') if not l.startswith('exec(') and not l.startswith('argv =')))
FDIR = os.path.join(NAV, 'f'); os.makedirs(FDIR, exist_ok=True)
mseed, qtag = MY[0], MY[1]
_spins_truth = spins


def spins_odom(fr):
    return _spins_truth([(f, o, o) for f, t, o in fr])


def map_tf(seed):
    S = json.load(open(f'{NAV}/g/gx4_s{seed}{SUF}.jsonl.slam.json')); N = S['nodes']
    O = np.array([n['odom'] for n in N]); Pn = np.array([n['pose'] for n in N])
    Nt = [n for n in N if n['truth']]
    P = np.array([n['pose'][:2] for n in Nt]); Q = np.array([n['truth'][:2] for n in Nt])
    pc, qc = P.mean(0), Q.mean(0); U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); Rm = (U @ Vt).T
    if np.linalg.det(Rm) < 0:
        Vt[-1] *= -1; Rm = (U @ Vt).T
    th = math.atan2(Rm[1, 0], Rm[0, 0]); t = qc - Rm @ pc
    open(f'{NAV}/g/gx4_s{seed}{SUF}.h2w', 'w').write(f'{t[0]:.4f},{t[1]:.4f},{math.degrees(th):.3f}')
    return O, Pn, np.array([t[0], t[1], th])


def build_map(seed):
    pk = f'{FDIR}/map_s{seed}{SUF}.pkl'
    if os.path.exists(pk):
        return pickle.load(open(pk, 'rb'))
    fr = frames(seed); sp = spins(fr); CL = clouds(seed); O, Pn, h2w = map_tf(seed)
    A, TF = [], []
    _nb = open(os.path.join(_here, 'nb.py')).read(); exec(_nb[_nb.index('def anchor_nodes'):_nb.index('\n\n\ndef two')], globals())
    AN = anchor_nodes(seed, CL, O)  # 17.32: node active during the spin, not the nearest over the whole run
    for ((a, b), c), n in zip(zip(sp, CL), AN):
        A.append(arr(spin_marks(fr, a, b), c['pos'], c['off']))
        TF.append((Pn[n, 2] - O[n, 2], O[n, :2].copy(), Pn[n, :2].copy(), float(np.hypot(*(O[n, :2] - c['ctr'])))))
    M = dict(A=A, CL=CL, TF=TF, h2w=h2w)
    pickle.dump(M, open(pk, 'wb'))
    return M


def to_map(tf, p):  # odometry point of a stored spin's run -> map frame
    a, o, pn = tf; c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_], [s_, c]]) @ (np.asarray(p) - o) + pn


t0 = time.time()
M = build_map(mseed); t1 = time.time()
globals()['spins'] = spins_odom
fr = frames(qtag); sp = spins(fr)
if not sp:
    print(json.dumps(dict(map=mseed, q=qtag, result='no_spin'))); sys.exit(0)
QS = os.environ.get('QSPIN')  # offline test: the QSPIN-th spin of a full run, end pose = its last frame
a, b = sp[int(QS)] if QS else max(sp, key=lambda x: x[1] - x[0])
CLq = clouds(qtag); Q = CLq[sp.index((a, b))]
Aq = arr(spin_marks(fr, a, b), Q['pos'], Q['off'])
cands = []
for si, (As, S) in enumerate(zip(M['A'], M['CL'])):
    n, th, d, sec = match2(Aq, As)
    if th is None or n < 2 or n < 1.5 * max(sec, 1):
        continue
    f, th2, d2 = search(Q, S, th, d)
    c_, s2 = math.cos(-th2), math.sin(-th2); di = -np.array([[c_, -s2], [s2, c_]]) @ d2
    fb = float(fscore(S, Q, np.array([-th2]), np.array([di[0]]), np.array([di[1]]))[0])
    cands.append((min(f, fb), n, sec, si, th2, d2))
t2 = time.time()
R = [json.loads(l) for l in open(LOGF(qtag)) if l.startswith('{"d_odom')]
oe, te = (fr[b][2], fr[b][1]) if QS else (R[-1][ODOKEY], R[-1]['truth'])
h = M['h2w']; c, s_ = math.cos(-h[2]), math.sin(-h[2])
tm = np.array([[c, -s_], [s_, c]]) @ (np.array(te[:2]) - h[:2]); tmth = te[2] - h[2]  # truth in the map frame (scoring)
out = dict(map=mseed, q=qtag, qspin=QS, spin_frames=[a, b], landmarks=len(Aq['b']), tof_pts=len(Q['P']), n_cands=len(cands),
           t_map_s=round(t1 - t0, 1), t_match_s=round(t2 - t1, 1), truth_map=[round(float(tm[0]), 3), round(float(tm[1]), 3), round(math.degrees(wrap(tmth)), 1)])
out['nearest_stored_m'] = round(min(float(np.hypot(*(to_map(tf[:3], c['ctr']) - tm))) for tf, c in zip(M['TF'], M['CL'])), 2)  # scoring only
ok = [x for x in cands if x[0] >= 0.8]
FSP = os.environ.get('FSP', '1') == '1'  # 17.31/17.32 whole-map free-space check: D 0.10 m, query points >= 0.8 m from the spin centre, V 0.08
if FSP and ok:
    import cv2
    raw = open(f'{NAV}/g/gx4_s{mseed}{SUF}.jsonl.slam.grid', 'rb').read(); k_ = raw.index(b'\n')
    gh = json.loads(raw[:k_]); G = np.frombuffer(raw[k_ + 1:], np.uint8).reshape(gh['h'], gh['w'])
    DOB = cv2.distanceTransform((G != 1).astype(np.uint8), cv2.DIST_L2, 5) * gh['res']
    def viol(x):
        f_, n_, sec_, si_, th_, d_ = x; tf_ = M['TF'][si_]; c_, s3 = math.cos(th_), math.sin(th_)
        W = np.array([to_map(tf_[:3], p_) for p_ in Q['P'] @ np.array([[c_, -s3], [s3, c_]]).T + d_ + M['CL'][si_]['ctr']])
        i_ = np.floor((W[:, 0] - gh['x0']) / gh['res']).astype(int); j_ = np.floor((W[:, 1] - gh['y0']) / gh['res']).astype(int)
        inb = (i_ >= 0) & (i_ < gh['w']) & (j_ >= 0) & (j_ < gh['h'])
        cell = np.full(len(W), 3); cell[inb] = G[j_[inb], i_[inb]]; dd = np.zeros(len(W)); dd[inb] = DOB[j_[inb], i_[inb]]
        far = np.hypot(*Q['P'].T) >= 0.8
        UNK[x[3]] = float(np.mean((cell == 3)[far])) if far.any() else 0.0
        return float(np.mean(((cell == 0) & (dd > 0.10))[far])) if far.any() else 0.0
    UNK = {}; UMAX = float(os.environ.get('UNKMAX', '0.3'))  # 17.33: the map must explain the query (far points in UNKNOWN cells <= 0.3)
    out['fsp_rejected'] = [(round(x[0], 2), x[1], x[3], round(viol(x), 3)) for x in ok if viol(x) > 0.08]
    ok = [x for x in ok if viol(x) <= 0.08]
    out['unk_rejected'] = [(round(x[0], 2), x[1], x[3], round(UNK[x[3]], 3)) for x in ok if UNK[x[3]] > UMAX]
    ok = [x for x in ok if UNK[x[3]] <= UMAX]
    if os.environ.get('UNKOUT') == '1': out['unk'] = {int(k): round(v, 3) for k, v in UNK.items()}
if ok:
    f, n, sec, si, th, d = max(ok, key=lambda x: x[0] + 0.02 * x[1])
    S = M['CL'][si]; tf = M['TF'][si]
    c, s_ = math.cos(th), math.sin(th)
    p_s = np.array([[c, -s_], [s_, c]]) @ (np.array(oe[:2]) - Q['ctr']) + d + S['ctr']  # end pose in the stored run's odometry
    pm = to_map(tf[:3], p_s); ym = wrap(oe[2] + th + tf[0])
    out.update(result='known', mcl_init=f'{pm[0]:.3f},{pm[1]:.3f},{math.degrees(ym):.2f}', stored=si, cam=n, second=sec, f=round(f, 3),
               err_m=round(float(np.hypot(*(pm - tm))), 3), err_deg=round(math.degrees(wrap(ym - tmth)), 1),
               rivals=sorted([(round(x[0], 2), x[1], x[3]) for x in ok if x[3] != si], reverse=True)[:4])
else:
    out.update(result='unknown', best=sorted([(round(x[0], 2), x[1], x[3]) for x in cands], reverse=True)[:4])
print(json.dumps(out))
if os.environ.get('NOLOG') != '1':
    open(f'{FDIR}/reloc.jsonl', 'a').write(json.dumps(out) + '\n')
if os.environ.get('DRAW') and ok:  # map frame, 8 m square around the truth: stored spin grey, query at the found pose red, at the truth green
    import cv2
    img = np.full((800, 800, 3), 255, np.uint8); ctr0 = tm
    px = lambda P: np.clip(((P - ctr0) * 100 + 400), 0, 799).astype(int)
    Ps = np.array([to_map(tf[:3], p + S['ctr']) for p in S['P']])
    def qmap(ox, oy, oth):  # query points with the robot's end pose at (ox, oy, oth) in the map frame
        dth = oth - oe[2]; c, s_ = math.cos(dth), math.sin(dth); Rm = np.array([[c, -s_], [s_, c]])
        return (Q['P'] + Q['ctr'] - np.array(oe[:2])) @ Rm.T + np.array([ox, oy])
    for P, col in ((Ps, (150, 150, 150)), (qmap(tm[0], tm[1], tmth), (0, 170, 0)), (qmap(pm[0], pm[1], ym), (0, 0, 230))):
        for x, y in px(P):
            img[799 - y, x] = col
    cv2.putText(img, f"{qtag} on map {mseed}: stored spin {si} grey; query at found pose red ({out['err_m']} m, {out['err_deg']} deg), at truth green", (5, 15), 0, 0.42, (0, 0, 0), 1)
    cv2.putText(img, f"cam {n}/{sec}, ToF f {f:.2f}; 8 m square, map frame", (5, 32), 0, 0.42, (0, 0, 0), 1)
    cv2.imwrite(os.environ['DRAW'], img)
