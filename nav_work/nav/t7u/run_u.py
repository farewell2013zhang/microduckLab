"""t7u/run_u.py TAG VAR: design 055 T7u - NanoTrack (cv2.TrackerNano, vision-sim/models/nanotrack, 1 thread) as the lock holder
on a recorded twin run. Lost = NanoTrack's own score < TH (env NANO_TH, default 0.6 = the old tracker's follower_trust, untuned).
VAR U1 (truth upper bound of holding): init from the truth visible-pixel box (box colour inside the projected box + 20 px)
  at the first visible frame; re-init from truth at the next visible frame after it is lost (own score) or, while the
  mover is visible, as soon as its point is off the mover (score_h 'near' rule: a box pixel within 25 px) = a drift event
  (that frame is output as it was, so it scores wrong once).
VAR U2 (h2 discovery + NanoTrack hold): h2's own output (runs/TAG.trk_aligned_Be7f_h2[b].jsonl) only for discovery: when no
  NanoTrack lock is active, an h2 frame with st=track, a net block (net=True), misses=0 and the point in the image is a lock
  -> NanoTrack init on h2's object-mask bbox (bb; else 48 px square at u,v). While NanoTrack holds, h2 is ignored (no switch);
  when NanoTrack drops, the output is 'acquire' until h2 gives the next such lock. (Offline approximation: h2's own state
  is not reset when NanoTrack drops.) No truth in U2.
Out t7u/out/TAG.trk_aligned_VAR.jsonl, rows as t7h (net=True, net_ms = NanoTrack ms; extra: ns = nano score, ev = event)."""
import sys, os, json, time, numpy as np, cv2
sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/t7'); sys.path.insert(0, '/Users/samsung-pc/MicroduckLab/nav_work/nav/g7')
cv2.setNumThreads(1)
from load import load, RUNS
from truth import box_mask
tag, var = sys.argv[1], sys.argv[2]
TH = float(os.environ.get('NANO_TH', '0.6')); SUF = os.environ.get('SUF', '')
F = load(tag)['F']; n = len(F['path'])
Z = np.load(f'{RUNS}/{tag}.truth.npz')
vis = (Z['inview'] > 0) & (Z['npx'] >= 40)
if var == 'U2':
    hp = f'{RUNS}/{tag}.trk_aligned_Be7f_h2.jsonl'
    if not os.path.exists(hp): hp = f'{RUNS}/{tag}.trk_aligned_Be7f_h2b.jsonl'
    H = [json.loads(l) for l in open(hp)]; assert len(H) == n
D = '/Users/samsung-pc/MicroduckLab/vision-sim/models/nanotrack/'
def make():
    p = cv2.TrackerNano_Params(); p.backbone = D + 'nanotrack_backbone_sim.onnx'; p.neckhead = D + 'nanotrack_head_sim.onnx'
    return cv2.TrackerNano_create(p)
def truth_box(i, bgr):
    m = box_mask(bgr); pm = np.zeros(m.shape, bool)
    pm[max(0, int(Z['y0'][i]) - 20):max(0, int(Z['y1'][i]) + 21), max(0, int(Z['x0'][i]) - 20):max(0, int(Z['x1'][i]) + 21)] = True
    ys, xs = np.nonzero(m & pm)
    if len(xs) < 40: return None
    return (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
def near(i, bgr, u, v):
    m = box_mask(bgr)
    x0, x1 = int(max(0, u - 25)), int(min(360, u + 26)); y0, y1 = int(max(0, v - 25)), int(min(640, v + 26))
    return bool(m[y0:y1, x0:x1].any()) and Z['x0'][i] - 60 <= u <= Z['x1'][i] + 60 and Z['y0'][i] - 60 <= v <= Z['y1'][i] + 60
def clipbox(x0, y0, x1, y1):
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(359, x1), min(639, y1)
    if x1 - x0 < 16: c = (x0 + x1) // 2; x0, x1 = max(0, c - 8), min(359, c + 8)
    if y1 - y0 < 16: c = (y0 + y1) // 2; y0, y1 = max(0, c - 8), min(639, c + 8)
    return (int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1))
out = open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t7u/out/{tag}.trk_aligned_{var}{SUF}.jsonl', 'w')
nt = None; ev_n = {}
for i in range(n):
    bgr = cv2.imread(F['path'][i])
    st, u, v, bb, sc, ms, ev, misses = 'acquire', None, None, None, 0.0, 0.0, '', 0
    if nt is not None:
        t0 = time.perf_counter(); ok, box = nt.update(bgr); sc = float(nt.getTrackingScore()); ms = (time.perf_counter() - t0) * 1000
        if sc < TH:
            nt = None; ev = 'lowscore'
        else:
            x, y, w, h = box; st = 'track'; u, v = x + w / 2, y + h / 2; bb = [int(x), int(y), int(x + w), int(y + h)]
    if var == 'U1' and vis[i]:
        if nt is not None and not near(i, bgr, u, v):
            ev = 'drift'; nt = None   # this frame stays as output (scores wrong); re-init now
        if nt is None:
            tb = truth_box(i, bgr)
            if tb is not None:
                nt = make(); nt.init(bgr, tb); ev = ev + '+init'
                if st != 'track':
                    st = 'track'; u, v = tb[0] + tb[2] / 2, tb[1] + tb[3] / 2; bb = [tb[0], tb[1], tb[0] + tb[2], tb[1] + tb[3]]
    if var == 'U2' and nt is None:
        r = H[i]
        if r['st'] == 'track' and r['net'] and r['misses'] == 0 and r['u'] is not None and 0 <= r['u'] < 360 and 0 <= r['v'] < 640:
            if r['bb']: b = clipbox(*r['bb'])
            else: b = clipbox(int(r['u']) - 24, int(r['v']) - 24, int(r['u']) + 24, int(r['v']) + 24)
            nt = make(); nt.init(bgr, b); ev = ev + '+init'
            st, u, v, bb = 'track', float(r['u']), float(r['v']), [b[0], b[1], b[0] + b[2], b[1] + b[3]]
    for e in ev.split('+'):
        if e: ev_n[e] = ev_n.get(e, 0) + 1
    out.write(json.dumps({'i': i, 'sim_t': float(F['sim_t'][i]), 'st': st, 'u': u, 'v': v, 'half': 0, 'score': sc, 'misses': misses,
                          'still': 0, 'ntg': 0, 'bb': bb, 'net': True, 'rs_ms': 0.0, 'net_ms': round(ms, 2), 'ns': round(sc, 3), 'ev': ev}) + '\n')
    if i % 1000 == 0: out.flush(); print(i, st, ev_n, flush=True)
out.close(); print('EVENTS', tag, var, ev_n)
