"""t42/clip42b.py TAG [TAG..] [--max N]: H.264 clips of RIGHT locks that T42 removed (user 2026-12-18).
Two kinds: (a) rej_T = a candidate on the true target judged 'still' and rejected; (b) ban_T = a new lock on the true target born
inside the 3 s ban left by an earlier rejection, dropped at once. Truth: lock point inside truth box +-15 px (same as stats42).
Left original | right: green = truth box, red cross = reported lock, magenta = hidden lock (candidate / banned), yellow text = event.
Clip: 1 s before the first candidate .. 2 s after the (last) removal, 15 fps. Output t42/draw/vid_*.mp4 (never overwrites)."""
import sys, json, os, numpy as np, cv2
from collections import defaultdict
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/g7')
from load import load
args = sys.argv[1:]; MAX = 4
if '--max' in args: i = args.index('--max'); MAX = int(args[i + 1]); args = args[:i] + args[i + 2:]
OUT = []
for tag in args:
    F = load(tag, f'{N}/t34/runs')['F']; Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); ts = Z['sim_t']
    S = json.load(open(f'{N}/t34/runs/{tag}.fx42.json'))
    rows = [json.loads(l) for l in open(f'{N}/t34/runs/{tag}.live.jsonl')]; rows = [r for r in rows if r.get('sim_t') is not None]
    rt = np.array([r['sim_t'] for r in rows]); byid = defaultdict(list)
    for r in rows:
        if r.get('u') is not None: byid[r['id']].append(r)
    def right(r):
        j = int(np.clip(np.searchsorted(ts, r['sim_t']), 0, len(ts) - 1))
        if Z['amb'][j] > 0 or Z['unk19'][j] > 0 or Z['inview'][j] <= 0 or not np.isfinite(Z['x0'][j]): return False
        return Z['x0'][j] - 15 <= r['u'] <= Z['x1'][j] + 15 and Z['y0'][j] - 15 <= r['v'] <= Z['y1'][j] + 15
    rej = [c for c in S['recs'] if c['res'] == 'rej']; ev = []
    for c in S['recs']:
        rr = [r for r in byid.get(c['id'], []) if r['sim_t'] <= c['t1'] + 1e-6]
        if c['res'] == 'rej' and rr and right(rr[-1]): ev.append(('rej', c['t0'], c['t1'], c, None))
        if c['res'] == 'banned' and byid.get(c['id']) and right(byid[c['id']][0]):
            src = [q for q in rej if q['t1'] <= c['t0'] <= q['t1'] + 3.0]
            q = max(src, key=lambda q: q['t1']) if src else None
            ev.append(('ban', q['t0'] if q else c['t0'], c['t0'], c, q))
    # merge events whose windows overlap (one clip per episode); keep the longest-visible ones first
    ev.sort(key=lambda e: e[1]); eps = []
    for e in ev:
        if eps and e[1] - 1.0 <= eps[-1]['b'] + 2.0: eps[-1]['ev'].append(e); eps[-1]['b'] = max(eps[-1]['b'], e[2])
        else: eps.append(dict(a=e[1], b=e[2], ev=[e]))
    print(tag, 'right removed', len(ev), '(rej', sum(e[0] == 'rej' for e in ev), 'ban', sum(e[0] == 'ban' for e in ev), ') episodes', len(eps))
    def vis(a):
        j = int(np.searchsorted(ts, a)); k = j
        while k < len(ts) and Z['inview'][k] > 0: k += 1
        return ts[min(k, len(ts) - 1)] - ts[min(j, len(ts) - 1)]
    eps.sort(key=lambda e: -vis(e['b']))
    for e in eps[:MAX]:
        kinds = '+'.join(sorted(set(x[0] for x in e['ev'])))
        fn = f"{N}/t42/draw/vid_{kinds}_T_{tag}_t{e['a']:.1f}.mp4"
        if os.path.exists(fn): continue
        idx = np.flatnonzero((F['sim_t'] >= e['a'] - 1.0) & (F['sim_t'] <= e['b'] + 2.0)); tmp = fn[:-4] + '.tmp.mp4'; vw = None
        for m in idx:
            st = F['sim_t'][m]; img = cv2.imread(F['path'][m]); r = img.copy()
            j = int(np.clip(np.searchsorted(ts, st), 0, len(ts) - 1))
            if Z['inview'][j] > 0 and np.isfinite(Z['x0'][j]):
                cv2.rectangle(r, (int(Z['x0'][j]), int(Z['y0'][j])), (int(Z['x1'][j]), int(Z['y1'][j])), (0, 255, 0), 2)
            k = int(np.clip(np.searchsorted(rt, st), 0, len(rt) - 1)); rw = rows[k]
            if rw.get('u') is not None:
                col = (0, 0, 255) if rw['st'] == 'track' else (255, 0, 255)
                cv2.drawMarker(r, (int(rw['u']), int(rw['v'])), col, cv2.MARKER_CROSS, 24, 3)
            lines = [f"t {st:.2f}  state {rw['st']}  turn {rw.get('turn', '')}"]
            for kind, a, b, c, q in e['ev']:
                if kind == 'rej':
                    if a <= st < b: lines.append(f"candidate id{c['id']}: looking ({a:.1f}-{b:.1f})")
                    elif st >= b: lines.append(f"id{c['id']} REJECTED 'still' at {b:.1f} -> ban 3 s")
                else:
                    if q and q['t1'] <= st < b: lines.append(f"ban from id{q['id']} (rejected {q['t1']:.1f})")
                    if st >= b: lines.append(f"id{c['id']} on target born in ban at {b:.1f} -> DROPPED")
            for i, t in enumerate(lines[-4:]):
                cv2.putText(r, t, (4, 18 + 18 * i), 0, 0.45, (0, 0, 0), 3); cv2.putText(r, t, (4, 18 + 18 * i), 0, 0.45, (0, 255, 255), 1)
            p = np.hstack([img, r])
            if vw is None: vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'avc1'), 15, (p.shape[1], p.shape[0]))
            vw.write(p)
        if vw is None: continue
        vw.release(); cap = cv2.VideoCapture(tmp); okr, _ = cap.read(); nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
        os.rename(tmp, fn); OUT.append(fn); print(fn, 'frames', nfr, 'readable', okr, 'visible after', round(vis(e['b']), 1), 's')
print('clips', len(OUT))
