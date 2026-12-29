"""t42/clip42c.py TAG T0 T1: H.264 clip of a fixed sim-time window (user 2026-12-18: show the target moving, stopping, being rejected /
banned, restarting). Left original | right: green truth box (+ target speed / distance), red cross = reported lock, magenta = hidden lock,
yellow lines = T42 events (candidate looking / rejected / banned birth) up to now. Out t42/draw/vidw_TAG_tT0-T1.mp4 (never overwrites)."""
import sys, json, os, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/g7')
from load import load
tag, T0, T1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
F = load(tag, f'{N}/t34/runs')['F']; Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); ts = Z['sim_t']
S = json.load(open(f'{N}/t34/runs/{tag}.fx42.json')); ev = [c for c in S['recs'] if T0 <= c['t0'] <= T1]
rows = [json.loads(l) for l in open(f'{N}/t34/runs/{tag}.live.jsonl')]; rows = [r for r in rows if r.get('sim_t') is not None]
rt = np.array([r['sim_t'] for r in rows])
fn = f'{N}/t42/draw/vidw_{tag}_t{T0:.0f}-{T1:.0f}.mp4'; assert not os.path.exists(fn)
tmp = fn[:-4] + '.tmp.mp4'; vw = None
for m in np.flatnonzero((F['sim_t'] >= T0) & (F['sim_t'] <= T1)):
    st = F['sim_t'][m]; img = cv2.imread(F['path'][m]); r = img.copy()
    j = int(np.clip(np.searchsorted(ts, st), 0, len(ts) - 1))
    if Z['inview'][j] > 0 and np.isfinite(Z['x0'][j]):
        cv2.rectangle(r, (int(Z['x0'][j]), int(Z['y0'][j])), (int(Z['x1'][j]), int(Z['y1'][j])), (0, 255, 0), 2)
    k = int(np.clip(np.searchsorted(rt, st), 0, len(rt) - 1)); rw = rows[k]
    if rw.get('u') is not None:
        cv2.drawMarker(r, (int(rw['u']), int(rw['v'])), (0, 0, 255) if rw['st'] == 'track' else (255, 0, 255), cv2.MARKER_CROSS, 24, 3)
    sp = Z['speed'][j]
    lines = [f"t {st:.1f}  target {'MOVING' if sp > 0.05 else 'stopped'} {sp:.2f} m/s  {Z['dist'][j]:.1f} m  {'in view' if Z['inview'][j] > 0 else 'out of view'}",
             f"tracker: {rw['st']}"]
    for c in ev:
        if c['res'] == 'banned':
            if st >= c['t0']: lines.append(f"{c['t0']:.1f} new lock id{c['id']} in ban -> dropped")
        else:
            if c['t0'] <= st < c['t1']: lines.append(f"id{c['id']}: stop and look ({c['t0']:.1f}-)")
            elif st >= c['t1']: lines.append(f"{c['t1']:.1f} id{c['id']} -> {dict(rej='REJECTED still, ban 3 s', ok='confirmed moving', unk='cannot tell, reported').get(c['res'], c['res'])}")
    for i, tx in enumerate(lines[:2] + lines[2:][-4:]):
        for im_ in (r,):
            cv2.putText(im_, tx, (4, 18 + 18 * i), 0, 0.42, (0, 0, 0), 3); cv2.putText(im_, tx, (4, 18 + 18 * i), 0, 0.42, (0, 255, 255), 1)
    p = np.hstack([img, r])
    if vw is None: vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'avc1'), 15, (p.shape[1], p.shape[0]))
    vw.write(p)
vw.release(); cap = cv2.VideoCapture(tmp); okr, _ = cap.read(); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
os.rename(tmp, fn); print(fn, 'frames', n, 'readable', okr)
