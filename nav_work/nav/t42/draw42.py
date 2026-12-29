"""t42/draw42.py LIST.json [NCLIP]: pictures (original | result) of the candidates in a stats42 draw list (right rejected / wrong
confirmed or reported after fixation) and H.264 clips of the first NCLIP fixations of each tagged run (1 s before birth .. 1.5 s after
the decision). Result side: green = truth box, red cross = the candidate's lock point, text = verdict / camera turn / fixation state.
Output t42/draw/ (new names only, never overwrites)."""
import sys, json, os, numpy as np, cv2
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/g7')
from load import load
os.makedirs(f'{N}/t42/draw', exist_ok=True)
L = json.load(open(sys.argv[1])); NCLIP = int(sys.argv[2]) if len(sys.argv) > 2 else 0
cache = {}
def run(tag):
    if tag not in cache:
        F = load(tag, f'{N}/t34/runs')['F']; Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz')
        rows = [json.loads(l) for l in open(f'{N}/t34/runs/{tag}.live.jsonl')]; rows = [r for r in rows if r.get('sim_t') is not None]
        cache[tag] = (F, Z, rows, np.array([r['sim_t'] for r in rows]))
    return cache[tag]
def panel(tag, st, note):
    F, Z, rows, rt = run(tag)
    m = int(np.clip(np.searchsorted(F['sim_t'], st), 0, len(F['sim_t']) - 1)); j = int(np.clip(np.searchsorted(Z['sim_t'], st), 0, len(Z['sim_t']) - 1))
    img = cv2.imread(F['path'][m]); r = img.copy()
    if Z['inview'][j] > 0 and np.isfinite(Z['x0'][j]):
        cv2.rectangle(r, (int(Z['x0'][j]), int(Z['y0'][j])), (int(Z['x1'][j]), int(Z['y1'][j])), (0, 255, 0), 2)
    k = int(np.clip(np.searchsorted(rt, st), 0, len(rt) - 1)); rw = rows[k]
    if rw.get('u') is not None:
        col = (0, 0, 255) if rw['st'] == 'track' else (255, 0, 255)
        cv2.drawMarker(r, (int(rw['u']), int(rw['v'])), col, cv2.MARKER_CROSS, 24, 3)
    fx = rw.get('fx42') or {}
    cv2.putText(r, f"{rw['st']} {fx.get('s', '')} w {fx.get('w', '')}", (4, 20), 0, 0.5, (0, 0, 255), 2)
    cv2.putText(r, note, (4, 40), 0, 0.45, (0, 0, 255), 2)
    return np.hstack([img, r])
out = []
for d in L:
    fn = f"{N}/t42/draw/{d['res']}_{d['lab']}_{d['tag']}_id{d['id']}_t{d['sim_t']:.1f}.jpg"
    if os.path.exists(fn): continue
    cv2.imwrite(fn, panel(d['tag'], d['sim_t'], f"{d['res']} label {d['lab']} score {d.get('score')} after {d.get('after_s')}s")); out.append(fn)
print('pictures', len(out))
if NCLIP:
    for tag in sorted(set(d['tag'] for d in L)):
        S = json.load(open(f'{N}/t34/runs/{tag}.fx42.json'))
        recs = [c for c in S['recs'] if c['res'] in ('ok', 'rej')][:NCLIP]
        for c in recs:
            fn = f"{N}/t42/draw/clip_{tag}_k{c.get('key')}_{c['res']}_t{c['t0']:.1f}.mp4"
            if os.path.exists(fn): continue
            F = run(tag)[0]; ts = F['sim_t']; idx = np.flatnonzero((ts >= c['t0'] - 1.0) & (ts <= c['t1'] + 1.5))
            if len(idx) == 0: continue
            vw = None; tmp = fn[:-4] + '.tmp.mp4'
            for m in idx:
                p = panel(tag, ts[m], f"cand k{c.get('key')} -> {c['res']} at {c['t1']:.1f}s (t {ts[m]:.2f})")
                if vw is None: vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'avc1'), 15, (p.shape[1], p.shape[0]))
                vw.write(p)
            vw.release()
            cap = cv2.VideoCapture(tmp); okr, _ = cap.read(); nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
            os.rename(tmp, fn); print(fn, 'frames', nfr, 'readable', okr)
