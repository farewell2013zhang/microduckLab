"""t42b/clip42g.py TAG [TAG..] [--max N]: H.264 clips of T42b ban decisions (frames must be kept, KEEPF=1).
Kinds: ban_T = a RIGHT lock (true target MOVING > 0.05 m/s, normal box; huge boxes / stopped targets skipped) born in a spot that tested 'same' (no colour change) -> dropped by the ban;
       chg_F = a WRONG lock born in a changed spot, judged move / cannot tell -> let through (reported);
       bpass_F = a WRONG lock born in a spot that could not be tested -> no ban -> let through.
Truth: lock point inside truth box +-15 px (as stats42). Left original | right: green = truth box, red cross = reported lock,
magenta cross = hidden lock (candidate / banned), spot box: blue = same, orange = changed, grey = cannot tell; yellow text = event.
Clip: 1 s before the spot's rejection .. 2 s after the decision, 15 fps. Output t42b/draw/vid_KIND_TAG_tT.mp4 (never overwrites)."""
import sys, json, os, numpy as np, cv2
from collections import defaultdict
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; sys.path.insert(0, f'{N}/t7'); sys.path.insert(0, f'{N}/g7')
from load import load
args = sys.argv[1:]; MAX = 3
PRUNE = '--prune' in args; args = [a for a in args if a != '--prune']
if '--max' in args: i = args.index('--max'); MAX = int(args[i + 1]); args = args[:i] + args[i + 2:]
OUT = []
SC = {'same': (255, 128, 0), 'chg': (0, 140, 255), 'unk': (160, 160, 160)}
for tag in args:
    if not os.path.isdir(f'{N}/t34/runs/{tag}_frames'): print(tag, 'no frames'); continue
    F = load(tag, f'{N}/t34/runs')['F']; Z = np.load(f'{N}/t34/truth/{tag}.truth19.npz'); ts = Z['sim_t']
    S = json.load(open(f'{N}/t34/runs/{tag}.fx42.json'))
    spots = {s['k']: s for s in S.get('spots', [])}; bycid = {s['cid']: s for s in spots.values()}
    rows = [json.loads(l) for l in open(f'{N}/t34/runs/{tag}.live.jsonl')]; rows = [r for r in rows if r.get('sim_t') is not None]
    rt = np.array([r['sim_t'] for r in rows]); byid = defaultdict(list)
    for r in rows:
        if r.get('u') is not None: byid[r['id']].append(r)
    def right(r):
        j = int(np.clip(np.searchsorted(ts, r['sim_t']), 0, len(ts) - 1))
        if Z['amb'][j] > 0 or Z['unk19'][j] > 0 or Z['inview'][j] <= 0 or not np.isfinite(Z['x0'][j]): return None
        if not (Z['x0'][j] - 15 <= r['u'] <= Z['x1'][j] + 15 and Z['y0'][j] - 15 <= r['v'] <= Z['y1'][j] + 15): return False
        if Z['x1'][j] - Z['x0'][j] > 360 or Z['y1'][j] - Z['y0'][j] > 640 or Z['speed'][j] <= 0.05: return None   # huge box / stopped target (not-target or stopped-held): not clipped
        return True
    ev = []
    for c in S['recs']:
        rr = [r for r in byid.get(c['id'], []) if r['sim_t'] <= c['t1'] + 1e-6]
        if not rr: continue
        l = right(rr[-1])
        ks = c.get('spots') or c.get('hit') or []
        sp = [spots[k] for k in ks if k in spots]
        a = min([s['t'] for s in sp], default=c['t0'])
        if c['res'] == 'banned' and l is True: ev.append(('ban_T', a, c['t1'], c, sp))
        elif c['res'] == 'rej' and l is True: ev.append(('rej_T', c['t0'], c['t1'], c, sp))
        elif c.get('src') == 'chg' and c['res'] in ('ok', 'unk', 'timeout') and l is False: ev.append(('chg_F', a, c['t1'], c, sp))
        elif c['res'] == 'bpass' and l is False: ev.append(('bpass_F', a, c['t1'], c, sp))
    print(tag, 'events', dict((k, sum(e[0] == k for e in ev)) for k in ('ban_T', 'rej_T', 'chg_F', 'bpass_F')))
    if PRUNE:   # keep only frames within -3..+3 s (plus the spot's life before) of key events; delete the rest (coordinator 2026-12-18)
        keep = np.zeros(len(F['sim_t']), bool)
        for kind, a, b, c, sp in ev: keep |= (F['sim_t'] >= min(a, c['t0']) - 3.0) & (F['sim_t'] <= b + 3.0)
        nd = 0
        for m in np.flatnonzero(~keep):
            if os.path.exists(F['path'][m]): os.remove(F['path'][m]); nd += 1
        json.dump([[e[0], e[1], e[2], e[3]['id']] for e in ev], open(f'{N}/t42b/res/events_{tag}.json', 'w'))
        print(tag, 'pruned: kept', int(keep.sum()), 'deleted', nd); continue
    done = defaultdict(int)
    for kind, a, b, c, sp in ev:
        if done[kind] >= MAX: continue
        fn = f"{N}/t42b/draw/vid_{kind}_{tag}_t{b:.1f}.mp4"
        if os.path.exists(fn): continue
        idx = np.flatnonzero((F['sim_t'] >= a - 1.0) & (F['sim_t'] <= b + 2.0)); tmp = fn[:-4] + '.tmp.mp4'; vw = None
        for m in idx:
            st = F['sim_t'][m]; img = cv2.imread(F['path'][m])
            if img is None: continue
            r = img.copy()
            j = int(np.clip(np.searchsorted(ts, st), 0, len(ts) - 1))
            if Z['inview'][j] > 0 and np.isfinite(Z['x0'][j]):
                cv2.rectangle(r, (int(Z['x0'][j]), int(Z['y0'][j])), (int(Z['x1'][j]), int(Z['y1'][j])), (0, 255, 0), 2)
            lines = []
            for s in sp:
                lg = [x for x in s['log'] if s['t'] + x[0] <= st + 1e-6]
                if st < s['t']: continue
                if lg and s['t'] + lg[-1][0] > st - 0.15:
                    x = lg[-1]
                    if x[2] is not None:
                        x0, y0, x1, y1 = [2 * q for q in x[2]]; cv2.rectangle(r, (x0, y0), (x1, y1), SC[x[1]], 2)
                    lines.append(f"spot {s['k']}: {x[1]}" + (f" changed {x[3]:.2f} noise {x[4]}" if len(x) > 3 else ''))
            k = int(np.clip(np.searchsorted(rt, st), 0, len(rt) - 1)); rw = rows[k]
            if rw.get('u') is not None:
                col = (0, 0, 255) if rw['st'] == 'track' else (255, 0, 255)
                cv2.drawMarker(r, (int(rw['u']), int(rw['v'])), col, cv2.MARKER_CROSS, 24, 3)
            lines = [f"t {st:.2f}  state {rw['st']}"] + lines
            if st >= b:
                lines.append({'ban_T': f"id{c['id']} on target, spot unchanged -> DROPPED",
                              'chg_F': f"id{c['id']} wrong, spot changed -> judged {c['res']} -> reported",
                              'bpass_F': f"id{c['id']} wrong, spot untestable -> no ban", 'rej_T': f"id{c['id']} on moving target judged still -> REJECTED"}[kind])
            elif c.get('src') == 'chg' and st >= c['t0']: lines.append(f"id{c['id']} in changed spot: looking")
            for i, t in enumerate(lines[-5:]):
                cv2.putText(r, t, (4, 18 + 18 * i), 0, 0.45, (0, 0, 0), 3); cv2.putText(r, t, (4, 18 + 18 * i), 0, 0.45, (0, 255, 255), 1)
            p = np.hstack([img, r])
            if vw is None: vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'avc1'), 15, (p.shape[1], p.shape[0]))
            vw.write(p)
        if vw is None: continue
        vw.release(); cap = cv2.VideoCapture(tmp); okr, _ = cap.read(); nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
        os.rename(tmp, fn); OUT.append(fn); done[kind] += 1; print(fn, 'frames', nfr, 'readable', okr)
print('clips', len(OUT))
