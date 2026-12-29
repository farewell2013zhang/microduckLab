"""T5 ToF cue stretches: length of consecutive search frames labelled 'cue', and whether the mover truth lies on the
aimed bearing (+-13 deg) / is seen, and how far the mover is from the robot"""
import json, glob, numpy as np
w = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
tot = []; good = 0; n = 0
for fn in sorted(glob.glob('/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/runs/t5d_[lu]_s*.jsonl')):
    if fn.count('.') > 1: continue
    S = []; cur = None
    for l in open(fn):
        if not l.startswith('{"d_odom'): continue
        r = json.loads(l); f = r.get('follow') or {}
        isc = (f.get('srch') or {}).get('lbl') == 'cue'
        if isc:
            aim = f.get('aim'); od = r['odom']
            on = aim is not None and abs(w(aim - (od[2] + f['brg_t']))) < np.radians(13.1)
            if cur is None: cur = [r['sim_t'], r['sim_t'], 0, 0, []]
            cur[1] = r['sim_t']; cur[2] += 1; cur[3] += on; cur[4].append(f['dist_t'])
        elif cur is not None:
            S.append(cur); cur = None
    if cur: S.append(cur)
    L = [s[1] - s[0] for s in S]; tot += L
    n += sum(s[2] for s in S); good += sum(s[3] for s in S)
    print(fn.split('/')[-1], 'cue stretches', len(S), 'longest s', [round(x, 1) for x in sorted(L)[-4:]], 'aim on mover bearing %.0f%%' % (100 * sum(s[3] for s in S) / max(1, sum(s[2] for s in S))))
tot = np.array(tot); print('all stretches', len(tot), 'total %.0f s, median %.1f s, >10 s: %d' % (tot.sum(), np.median(tot), (tot > 10).sum()), 'aim on mover bearing %.0f%%' % (100 * good / n))
# long stretches: mover speed and whether the mover was in view at all during them
print('--- stretches > 8 s')
for fn in sorted(glob.glob('/Users/samsung-pc/MicroduckLab/nav_work/nav/t5/runs/t5d_[lu]_s*.jsonl')):
    if fn.count('.') > 1: continue
    R = [json.loads(l) for l in open(fn) if l.startswith('{"d_odom')]
    i = 0
    while i < len(R):
        f = R[i].get('follow') or {}
        if (f.get('srch') or {}).get('lbl') == 'cue':
            j = i
            while j + 1 < len(R) and ((R[j + 1].get('follow') or {}).get('srch') or {}).get('lbl') == 'cue': j += 1
            if R[j]['sim_t'] - R[i]['sim_t'] > 8:
                seg = [x['follow'] for x in R[i:j + 1]]
                sp = np.array([x.get('spd_t') or 0 for x in seg]); dd = np.array([x['dist_t'] for x in seg])
                aim = [x.get('aim') for x in seg]
                print(f"{fn.split('/')[-1]} t {R[i]['t']:.0f}-{R[j]['t']:.0f}: mover speed median {np.median(sp):.2f}, moving share {np.mean(sp>0.1):.2f}, dist {np.median(dd):.1f} m, in view {np.mean([x['in_view'] for x in seg]):.2f}, aim spread {np.degrees(np.std(np.unwrap([a for a in aim if a is not None]))):.0f} deg, n_cue {seg[0]['t5']['n_cue']}->{seg[-1]['t5']['n_cue']}")
            i = j + 1
        else: i += 1
