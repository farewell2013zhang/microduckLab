# t27 open-loop copy of score_h27.py: recordings t27/runs, truth t27/truth/TAG.truth19.npz, rows t27/ol/out, outputs t27/ol/sc.
# t19/truth/score_h19.py TAG SUF [--draw]: copy of t18/score_h17.py. Tracker rows from t18/out (env TRK_DIR overrides), outputs to t19/truth
# (frames_TAG_SUF_{v|v19}.npz, out/TAG.score_SUF_{v|v19}_h.json). TRUTH=v: identical to score_h17 (T7v, SRC_RUNS/TAG.truth.npz);
# TRUTH=v19: t19/truth/TAG.truth19.npz (near-plane clipped outline + close-range unknowns, truth19.py).
# t9/score_h9.py TAG SUF: copy of t8/score_h8.py; recording/truth from env SRC_RUNS (t8/runs or t7/runs), tracker rows t9/out/TAG.trk_SUF.jsonl,
# writes t9/frames_TAG_SUF_v.npz, t9/out/TAG.score_SUF_v_h.json, t9/draw/draw_TAG_SUF/.
# t8/score_h8.py: copy of t7h/score_h.py reading t8/runs, writing t8/frames_* and t8/draw/draw_*.
"""t7h/score_h.py TAG MODE [--draw]: copy of t7/score.py + the T7h split of tracking time (block 'T7h' at the end, printed as
'H ...' and stored under res['h'] in runs/TAG.score_MODE_h.json; per-frame arrays in t7h/frames_TAG_MODE.npz):
  (a) mover visible (vis, as below): on / wrong as before;
  (b) mover not visible (~vis: out of image, occluded, < 40 px): 'predicting' - azimuth error between the tracker's ray
      (its u, v, even far off the picture, through the TRUE camera pose as t7/truth.py) and the true camera->mover
      azimuth; correct if <= HTOL (10) deg. The old metric is printed unchanged above.
t7/score.py TAG MODE [--draw]: design 055 T7 - the real tracker (runs/TAG.trk_MODE.jsonl) against the camera truth
(runs/TAG.truth.npz) and against the fake tracker's model / its live output in the same run.
Truth per frame: visible = box in view with >= VIS_PX (40) box-colour pixels (occlusion and partly out of frame count);
moving = > 0.1 m/s (fake tracker's acquire rule). Tracker on the mover = 'track' and a visible box pixel within 25 px (~3 deg) of its point
(box hidden: inside the projected bbox + 10 px; a part lock is a lock); 'track' elsewhere = wrong. Bearing: trunk-frame azimuth of the tracker's
pixel ray with the head attitude of MODE vs the azimuth of the visible box pixels' centroid with the aligned head.
Prints a table row set and writes runs/TAG.score_MODE.json; --draw: every wrong lock and every loss while visible,
original | result, into t7/draw_TAG_MODE/."""
import sys, json, os, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
from load import load, robotd_at, latest_before, RUNS
RUNS = os.environ.get('SRC_RUNS', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t27/runs'); O9 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t27/truth'; OUT20 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t27/ol/sc'
TRK = os.environ.get('TRK_DIR', '/Users/samsung-pc/MicroduckLab/nav_work/nav/t27/ol/out')
V19 = os.environ.get('TRUTH') == 'v19'
from cam import cam_pose, pix_dir, F as FPX, CX, CY

tag, mode = sys.argv[1], sys.argv[2]; DRAW = '--draw' in sys.argv
VIS_PX = 40; PAD = 10
D = load(tag, RUNS); R, F = D['R'], D['F']
sy = json.load(open(f'{RUNS}/{tag}.sync.json'))
Z = np.load(f'{O9}/{tag}.truth19.npz' if V19 else f'{RUNS}/{tag}.truth.npz')
K = [json.loads(l) for l in open(f'{TRK}/{tag}.trk_{mode}.jsonl')]
n = len(K)
assert np.allclose([k['sim_t'] for k in K], Z['sim_t'][:n])
Z = {k: v[:n] for k, v in Z.items()}
t = Z['sim_t']
trk = np.array([k['st'] == 'track' for k in K])
u = np.array([k['u'] if k['u'] is not None else np.nan for k in K]); v = np.array([k['v'] if k['v'] is not None else np.nan for k in K])
TV = os.environ.get('TRUTH') in ('v', 'v19')   # T7v: registered-outline truth; cannot-tell frames (same-coloured object touching the box) are not scored
unk = (Z['inview'] > 0) & (Z['amb'] > 0) if TV else np.zeros(n, bool)
vis = (Z['inview'] > 0) & ((Z['npx_v'] if TV else Z['npx']) >= VIS_PX) & ~unk
mov = Z['speed'] > 0.1
inbb = (u >= Z['x0'] - PAD) & (u <= Z['x1'] + PAD) & (v >= Z['y0'] - PAD) & (v <= Z['y1'] + PAD)
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7')
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t8'); from truth_8 import box_mask, truth_v
if V19:
    sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t19/truth'); from truth19 import truth_v19 as truth_v
near = np.zeros(n, bool)   # a visible box pixel within NEAR px of the tracker's point (polygon-gated as truth.py)
NEAR = 25
span = np.full((n, 2), np.nan)   # columns of the visible box pixels (polygon-gated)
NPX = Z['npx_v'] if TV else Z['npx']
for i in np.nonzero(trk & (NPX > 0))[0]:
    bgr = cv2.imread(F['path'][i]); m = box_mask(bgr)
    pm = np.zeros(m.shape, bool); pm[max(0, int(Z['y0'][i]) - 20):max(0, int(Z['y1'][i]) + 21), max(0, int(Z['x0'][i]) - 20):max(0, int(Z['x1'][i]) + 21)] = True
    if TV: m = truth_v(bgr, Z, i)[0]; pm = m
    cols = np.nonzero((m & pm).any(0))[0]
    if len(cols): span[i] = cols.min(), cols.max()
    x0, x1 = int(max(0, u[i] - NEAR)), int(min(360, u[i] + NEAR + 1)); y0, y1 = int(max(0, v[i] - NEAR)), int(min(640, v[i] + NEAR + 1))
    near[i] = m[y0:y1, x0:x1].any() and (u[i] >= Z['x0'][i] - 60) and (u[i] <= Z['x1'][i] + 60) and (v[i] >= Z['y0'][i] - 60) and (v[i] <= Z['y1'][i] + 60)
on = trk & np.where((NPX > 0) & ~unk, near, inbb)
# bearing-level view (what navigation uses): the tracker's column within the box's visible columns +- 23 px (3 deg); hidden: the projected bbox
lo = np.where(np.isfinite(span[:, 0]), span[:, 0], Z['x0']) - 23; hi = np.where(np.isfinite(span[:, 1]), span[:, 1], Z['x1']) + 23
on_b = trk & (u >= lo) & (u <= hi)
if os.environ.get('SCORE_BEARING') == '1':
    on = on_b   # score everything at bearing level
wrong = trk & ~on
fps = 1 / np.median(np.diff(t))
gap = np.r_[False, np.diff(t) > 0.2]   # recorder gaps


def runs(b, merge=0):
    """maximal runs of True (start, end exclusive), runs separated by <= merge False frames joined"""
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


res = {'frames': n, 'fps': round(float(fps), 2), 'vis_s': float(vis.sum() / fps), 'vis_moving_s': float((vis & mov).sum() / fps)}
# acquisition: episodes of visible & moving (gaps <= 0.3 s joined) that start while not on the mover
acq = []; never = 0
for a, b in runs(vis & mov, merge=int(0.3 * fps)):
    if on[a]: continue
    k = np.nonzero(on[a:b])[0]
    if len(k): acq.append(t[a + k[0]] - t[a])
    else: never += 1
res['acquire'] = dict(episodes=len(acq) + never, acquired=len(acq), never=never,
                      median_s=float(np.median(acq)) if acq else None, p90_s=float(np.percentile(acq, 90)) if acq else None,
                      list_s=[round(float(x), 2) for x in acq])
# kept while visible
for nm, m in (('vis', vis), ('vis_moving', vis & mov), ('vis_still_lt3', vis & ~mov & (Z['still_s'] < 3.0))):
    res[f'kept_{nm}_pct'] = float(100 * on[m].mean()) if m.any() else None
# losses while visible: on -> not on (acquire or wrong) where the box is visible at the loss and 0.3 s before
loss = []
for i in range(1, n):
    if on[i - 1] and not on[i] and not gap[i]:
        w = slice(max(0, i - int(0.3 * fps)), i + 1)
        if vis[w].all():
            kind = 'still_drop' if Z['still_s'][i] >= 2.5 else ('to_wrong' if wrong[i] else 'lost')
            # did it come back within 0.5 s? (a blink, not a real loss)
            back = on[i:i + int(0.5 * fps)].any()
            loss.append(dict(i=i, t=float(t[i]), kind=kind, blink=bool(back), dist=float(Z['dist'][i]), speed=float(Z['speed'][i])))
res['losses_vis'] = dict(total=len(loss), blink=sum(l['blink'] for l in loss),
                         by_kind={k: sum(1 for l in loss if l['kind'] == k and not l['blink']) for k in ('lost', 'to_wrong', 'still_drop')})
# losses when the box stops being visible: how long the tracker keeps a (coasting) lock after it disappears
hold = []
for a, b in runs(vis):
    if b < n and on[b - 1]:
        k = b
        while k < n and trk[k] and not vis[k]: k += 1
        hold.append(t[min(k, n - 1)] - t[b - 1])
res['hold_after_hidden_s'] = dict(n=len(hold), median=float(np.median(hold)) if hold else None, p90=float(np.percentile(hold, 90)) if hold else None)
# still drop timing: for still stretches with a lock at their start, time from stop to drop
sd = []
for a, b in runs(~mov):
    if on[a]:
        k = a
        while k < b and on[k]: k += 1
        sd.append((t[min(k, n - 1)] - t[a], k < b))
res['still'] = dict(n=len(sd), dropped=sum(1 for x in sd if x[1]), drop_after_s=[round(float(x[0]), 2) for x in sd if x[1]])
# wrong locks
wr = runs(wrong, merge=3)
res['wrong'] = dict(events=len(wr), seconds=float(sum(b - a for a, b in wr) / fps), track_s=float(trk.sum() / fps),
                    per_min_tracking=float(len(wr) / max(trk.sum() / fps / 60, 1e-9)),
                    list=[dict(i=a, t=float(t[a]), dur=float((b - a) / fps), vis=bool(vis[a])) for a, b in wr])
# bearing errors (trunk frame), on-target visible frames
Sa = robotd_at(R, F['stamp_mono'] + sy['head_lag_ms'] * 1e6)
Sn = latest_before(R, F['recv_mono'])
def az(S, i, uu, vv):
    hd = {'now_quat': S['tq'][i], 'now_grav': S['grav'][i], 'now_h': float(S['th'][i]), 'tof_pos': S['tpos'][i]}
    C, Rwc = cam_pose(hd, 0.0, 0.0, 0.0, now=True)
    d = pix_dir(Rwc, np.array([uu]), np.array([vv]))[0]
    return np.arctan2(d[1], d[0])
sel = np.nonzero(on & vis & (Z['npx'] > 0))[0]
eb = {'image': [], 'image_outside_box': [], 'aligned': [], 'naive': []}
for i in sel:
    a_, b_ = span[i]
    if np.isfinite(a_):
        ang = lambda c: np.degrees(np.arctan((c - CX) / FPX))
        eb['image_outside_box'].append(0.0 if a_ <= u[i] <= b_ else min(abs(ang(u[i]) - ang(a_)), abs(ang(u[i]) - ang(b_))))
    tru = az(Sa, i, Z['cu'][i], Z['cv'][i])
    eb['image'].append(np.degrees(np.arctan((u[i] - CX) / FPX) - np.arctan((Z['cu'][i] - CX) / FPX)))
    eb['aligned'].append(np.degrees(np.angle(np.exp(1j * (az(Sa, i, u[i], v[i]) - tru)))))
    eb['naive'].append(np.degrees(np.angle(np.exp(1j * (az(Sn, i, u[i], v[i]) - tru)))))
res['bearing_deg'] = {k: dict(n=len(x), p50=float(np.percentile(np.abs(x), 50)), p95=float(np.percentile(np.abs(x), 95)),
                              bias=float(np.median(x)), gt6=float(100 * np.mean(np.abs(x) > 6))) for k, x in eb.items() if len(x)}
# fake tracker in the same run (its own visibility model and lock) on the frames' times
rows = [r for r in D['rows'] if r.get('follow')]
fs = np.array([r['sim_t0'] for r in rows]); o = np.argsort(fs)
fv = np.array([bool(r['follow'].get('in_view')) for r in rows])[o]; fl = np.array([bool(r['follow'].get('locked')) for r in rows])[o]
kk = np.clip(np.searchsorted(fs[o], t), 0, len(fs) - 1)
fvf, flf = fv[kk], fl[kk]
res['fake'] = dict(vis_s=float(fvf.sum() / fps), locked_and_vis_pct_of_camvis=float(100 * (flf & vis).sum() / max(vis.sum(), 1)),
                   camvis_but_fake_not=float((vis & ~fvf).sum() / fps), fake_but_cam_not=float((fvf & ~vis).sum() / fps))
ms_r = np.array([k.get('rs_ms', 0) for k in K]); ms_n = np.array([k.get('net_ms', 0) for k in K if k['net']])
res['time_ms'] = dict(rust_p50=float(np.median(ms_r)), rust_p90=float(np.percentile(ms_r, 90)), net_cpu_p50=float(np.median(ms_n)))
# breakdowns: camera yaw rate (robotd aligned head + odometry yaw) and distance
cy_ = np.unwrap(Sa['odom'][:, 2] + Sa['hy']); rt = np.degrees(np.abs(np.gradient(cy_, t)))
slow = rt < 20
res['by_cam_rate'] = {}
for nm, m in (('cam_lt20dps', slow), ('cam_ge20dps', ~slow)):
    ons = [a for a, b in wr if m[a]]
    res['by_cam_rate'][nm] = dict(share_time=float(m.mean()), wrong_onsets_per_min=float(len(ons) / max(m.sum() / fps / 60, 1e-9)),
                                  kept_vis_pct=float(100 * on[vis & m].mean()) if (vis & m).any() else None)
res['kept_vis_by_dist'] = {}
for lo_, hi_ in ((0, 1), (1, 2), (2, 4), (4, 99)):
    m = vis & (Z['dist'] >= lo_) & (Z['dist'] < hi_)
    res['kept_vis_by_dist'][f'{lo_}-{hi_}m'] = [float(m.sum() / fps), float(100 * on[m].mean()) if m.any() else None]
print('by_cam_rate', res['by_cam_rate']); print('kept_vis_by_dist [s, %]', res['kept_vis_by_dist'])
# ---- T7h: visible / predicting split
HTOL = float(os.environ.get('HTOL', '10'))
T = D['T']; st_ = T['st']; tr_ = T['trunk']
tx = np.interp(t, st_, tr_[:, 0]); ty = np.interp(t, st_, tr_[:, 1]); tw = np.interp(t, st_, T['yaw'])
herr = np.full(n, np.nan)
for i in np.nonzero(trk)[0]:
    hd = {'now_quat': Sa['tq'][i], 'now_grav': Sa['grav'][i], 'now_h': float(Sa['th'][i]), 'tof_pos': Sa['tpos'][i]}
    C, Rwc = cam_pose(hd, tx[i], ty[i], tw[i], now=True)
    d = pix_dir(Rwc, np.array([u[i]]), np.array([v[i]]))[0]
    herr[i] = np.degrees(abs(np.angle(np.exp(1j * (np.arctan2(d[1], d[0]) - np.arctan2(Z['my'][i] - C[1], Z['mx'][i] - C[0]))))))
hid = trk & ~vis & ~unk; tv = trk & vis
offi = ~((u >= 0) & (u < 360) & (v >= 0) & (v < 640))
hok = hid & (herr <= HTOL)
coast = np.array([k['misses'] > 0 for k in K])
he = herr[hid]
# T11 metric fix (§43.2): prediction-correct only over CARRIED locks = tracked & hidden frames whose lock id was on the visible
# target earlier ('real predictions'); tracked & hidden frames of locks never on target are background locks (wrong-lock time).
if 'id' in K[0]: lid_ = np.array([k.get('id', 0) for k in K])
else: lid_ = np.cumsum(np.r_[0, [(K[i]['st'] == 'track') and K[i - 1]['st'] != 'track' for i in range(1, n)]])
seen_ = set(); car = np.zeros(n, bool)
for i in range(n):
    if trk[i] and vis[i] and on[i]: seen_.add(int(lid_[i]))
    if hid[i] and int(lid_[i]) in seen_: car[i] = True
h = dict(pred_carried_share=float((hok & car).sum() / max(car.sum(), 1)), pred_carried_n=int(car.sum()),
         hid_never_on_s=float((hid & ~car).sum() / fps), hid_never_on_lucky_share=float((hok & ~car).sum() / max((hid & ~car).sum(), 1)))
h.update(track_s=float(trk.sum() / fps), track_vis_s=float(tv.sum() / fps), track_hid_s=float(hid.sum() / fps),
         vis_wrong_share=float((tv & ~on).sum() / max(tv.sum(), 1)), kept_vis_pct=res['kept_vis_pct'],
         pred_correct_share=float(hok.sum() / max(hid.sum(), 1)),
         pred_err_p50=float(np.percentile(he, 50)) if len(he) else None, pred_err_p90=float(np.percentile(he, 90)) if len(he) else None,
         pred_bad_s=float((hid & ~hok).sum() / fps),
         pred_bad_by={'offimg_coast': float((hid & ~hok & offi & coast).sum() / fps), 'inimg_coast': float((hid & ~hok & ~offi & coast).sum() / fps),
                      'inimg_net': float((hid & ~hok & ~offi & ~coast).sum() / fps), 'offimg_net': float((hid & ~hok & offi & ~coast).sum() / fps)},
         vis_wrong_s=float((tv & ~on).sum() / fps),
         bad_share=float(((tv & ~on) | (hid & ~hok)).sum() / max(trk.sum(), 1)),
         to_wrong=res['losses_vis']['by_kind']['to_wrong'], wrong_share_old=float(wrong.sum() / max(trk.sum(), 1)))
res['h'] = h
np.savez(f'{OUT20}/frames_{tag}_{mode}' + ('_v19' if V19 else '_v' if TV else '') + '.npz', trk=trk, vis=vis, on=on, herr=herr, coast=coast, offi=offi, u=u, v=v)
print('H', json.dumps(h))
json.dump(res, open(f'{OUT20}/out/{tag}.score_{mode}' + ('_v19' if V19 else '_v' if TV else '') + ('_brg' if os.environ.get('SCORE_BEARING') == '1' else '') + '_h.json', 'w'), indent=1)
pr = {k: v for k, v in res.items() if k not in ('wrong',)}
print(json.dumps(pr, indent=None)[:3000])
print('wrong', {k: v for k, v in res['wrong'].items() if k != 'list'})
for w in res['wrong']['list']: print('  wrong', w)
for l in loss: print('  loss', l)
if DRAW:
    dd = f'{OUT20}/draw/draw_{tag}_{mode}' + ('_v19' if V19 else '') + ('_brg' if os.environ.get('SCORE_BEARING') == '1' else ''); os.makedirs(dd, exist_ok=True)
    def panel(i, title):
        im = cv2.imread(F['path'][i]); r_ = im.copy()
        if np.isfinite(Z['x0'][i]):
            cv2.rectangle(r_, (int(Z['x0'][i]), int(Z['y0'][i])), (int(Z['x1'][i]), int(Z['y1'][i])), (0, 255, 0), 1)
        b = K[i]['bb']
        if b: cv2.rectangle(r_, (b[0], b[1]), (b[2], b[3]), (255, 0, 255), 2)
        if K[i]['st'] == 'track': cv2.drawMarker(r_, (int(u[i]), int(v[i])), (0, 0, 255), cv2.MARKER_CROSS, 24, 3)
        cv2.putText(r_, f'{title} f{i} t{t[i]:.2f}', (4, 16), 0, 0.45, (0, 0, 255), 1)
        cv2.putText(r_, f'{K[i]["st"]} vis{int(vis[i])} px{int(Z["npx"][i])} d{Z["dist"][i]:.1f} v{Z["speed"][i]:.2f}', (4, 34), 0, 0.45, (0, 0, 255), 1)
        return np.hstack([im, r_])
    paths = []
    for w in res['wrong']['list']:
        i = w['i']; p = f'{dd}/wrong_f{i}.jpg'; cv2.imwrite(p, np.vstack([panel(max(i - 1, 0), 'before'), panel(i, 'WRONG')])); paths.append(p)
    for l in loss:
        if l['blink'] and l['kind'] != 'lost': continue
        i = l['i']; p = f'{dd}/loss_{l["kind"]}{"_blink" if l["blink"] else ""}_f{i}.jpg'; cv2.imwrite(p, np.vstack([panel(i - 1, 'last on'), panel(i, 'LOSS')])); paths.append(p)
    print('drawn', len(paths), dd)
