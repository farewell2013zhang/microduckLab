"""diag45/look45b.py TAG: follow-up to look45 (finding: a slow image mover shifts < 1 full-res px per 60 ms frame, below the per-frame
threshold, so the fixate42 test - consecutive frames only - votes 'still'). Same cases, same candidate disk / point as look45 rows, same
fixate42 evidence and frame verdict, but each still frame k is compared with frame k-LAG (LAG 8 = 0.48 s, 15 = 0.9 s) through the
emulated-pose homography k-LAG -> k (long baseline while the camera stands). Decisions G{lag}_4 (online rule), G{lag}_2 (0..2 s),
G{lag}_L (0..4 s). Out out/TAG.look45b.jsonl (ci, dec, per-frame codes)."""
import sys, os, json
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
src = open(f'{N}/diag45/look45.py').read().split("t_s = time.time()")[0]
os.environ['ONLY'] = '0'; exec(src)
LAGS = (8, 15)
TMV = os.environ.get('TMV') == '1'   # candidate = seg truth mask (target cases only) -> out TAG.look45c.jsonl, keys GT{lag}_*
out = open(f'{OUT}/{tag}.look45' + ('c' if TMV else 'b') + '.jsonl', 'w'); cache = {}; n_ = 0
for l in open(f'{OUT}/{tag}.look45.jsonl'):
    r = json.loads(l)
    if TMV and r['lab'] in ('F', 'S'): continue
    t0 = r['t0']; i0 = r['i0']; lo = fidx(t0 - 4.0)
    res = dict(ci=r['ci'], dec={}, fr={})
    for lag in LAGS:
        fr_, vs = [], []
        for x in r['rows']:
            k = x['k']
            if 'eh' not in x or k - lag < lo: continue
            ch = cv2.resize(rgb_at(k, cache), (180, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
            ph = cv2.resize(rgb_at(k - lag, cache), (180, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
            if TMV:
                if Z['npx'][k] < 40: continue
                mm = cv2.resize(R4.mask_of(S, k).astype(np.uint8), (180, 320), interpolation=cv2.INTER_NEAREST) > 0
            else: mm = disk(x['u'], x['v'], 1, x['r'])
            e = evid(ch, ph, Hm(Z['Re'], Z['Ce'], k, k - lag), mm, 1)
            fr_.append(k); vs.append(fverdict(e))
        IVs = dict(zip(fr_, vs))
        sel = lambda a, b: [IVs[k] for k in fr_ if a <= T[k] - t0 <= b and Z['we'][k] < LO]
        on = online_rule(fr_, vs, Z['we'], i0, t0)[0]
        pf = 'GT' if TMV else 'G'
        res['dec'].update({f'{pf}{lag}_4': on, f'{pf}{lag}_2': decide(sel(0, 2)), f'{pf}{lag}_L': decide(sel(0, 4))})
        res['fr'][str(lag)] = [[k, VC[v]] for k, v in zip(fr_, vs)]
    out.write(json.dumps(res) + '\n'); n_ += 1
print(tag, 'look45b cases', n_, flush=True)
