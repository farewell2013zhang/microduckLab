"""t62/diag/stage62.py OUT.json ROWS.json DUMPDIR [DUMPDIR ...]: detector stage that lost each missed moving frame without a raw hit, from
the evalrun62 DUMP=1 per-frame dumps (same detector, outputs identical to the T61 ALL run) + the chunk logs (contra veto lines, objects).
Stage order along the pipeline (first failing one is reported); 'on truth' = >= 10 px inside the truth mask dilated 3 px, or for masks
the dsc hit overlap rule:
  no evidence            : stage-1 mover px (z >= Z0) < 10, W2b contradiction px < 10, no S3 cluster / S4 blob on truth
     + sub-flag 'bounded gain would seed' : bounded-gain (0..12.5 /m) mover px >= 10 on truth (diag59 case A, free gain absorbs the motion)
  no region (< RMIN)     : mover px >= 10 or con px >= 10 on truth, but no stage-1 / S1 region overlaps the truth
  no body (fill failed)  : a region overlaps, no verified body hits the truth
  body not strict        : bodies hit, none strict (verify: tests listed)
  con53 veto             : a strict body hits, all of them vetoed by the contradiction test (log 'contra veto f/i')
  not linked (NSEED)     : a strict non-vetoed body hits but no main object covers the frame (fewer than NSEED linked strict frames)
  S3 / S4 only, not output: only S3 cluster / S4 blob evidence on truth, no S3/S4 object (linking 3 of 6 / S4 rules)
  object, not covering   : a main object's raw track exists in the chunk around the frame (+-15 frames) but misses this frame
Writes {set|tag|f|k: stage} (+ details) to OUT."""
import sys, os, glob, pickle, json, re, zlib, collections
import numpy as np, cv2
H, W = 320, 180
outj, rowsj, dds = sys.argv[1], sys.argv[2], sys.argv[3:]
def uz(b): return np.unpackbits(np.frombuffer(zlib.decompress(b), np.uint8))[:H * W].reshape(H, W).astype(bool)
K7 = np.ones((7, 7), np.uint8); K9 = np.ones((9, 9), np.uint8); K17 = np.ones((17, 17), np.uint8)
rows = [r for r in json.load(open(rowsj)) if not r['hit'] and not r['raw']]
need = collections.defaultdict(list)
for r in rows: need[r['tag']].append(r)
DUMPS = {}
for dd in dds:
    for fn in glob.glob(f'{dd}/dump_*.pkl'):
        A = pickle.load(open(fn, 'rb')); main = os.path.join(os.path.dirname(fn), os.path.basename(fn)[5:])
        L = pickle.load(open(main, 'rb')) if os.path.exists(main) else None
        DUMPS[(A['tag'], A['a'], A['b'])] = (A, L)
# truth masks from the miss62 rows are not stored: re-read them
sys.path[:0] = ['/Users/samsung-pc/MicroduckLab/nav_work/nav/' + p for p in ('t58', 't53/e51', 'seg44', 't59', 't62')]
import ref46 as M, render44 as R4, lk51 as LK
import common61b as CB
TRC = {}
def truth(r):
    tag = r['tag']; f = r['f']
    if r['set'] in ('dY', 'm3yard'):
        cl = cv2.imread(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/' + ('t61' if r['set'] == 'm3yard' else 't60') + f'/truth/{tag}/{f:06d}.png', cv2.IMREAD_UNCHANGED)
        return cv2.resize((cl == 10 + r['k']).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    if tag not in TRC:
        if r['set'] == 'dP': import truth58 as TR
        else: import truth59 as TR
        TRC[tag] = (TR.seg(tag), np.load(TR.path(tag))['npx'] if hasattr(TR, 'path') else None)
    S, _ = TRC[tag]
    Z = dict(npx=S['npx'])
    return LK.truth_half(S, Z, f, R4)
def hitm(m, tm):
    d8 = cv2.dilate(tm.astype(np.uint8), K9) > 0; d16 = cv2.dilate(tm.astype(np.uint8), K17) > 0; ar = m.sum(); i8 = (m & d8).sum()
    return ar > 0 and (m & d16).sum() >= 0.1 * ar and (i8 >= 0.3 * ar or i8 >= 75)
res = {}; cnt = collections.Counter(); TCNT = collections.Counter(); VCNT = collections.Counter()
for tag, rs in need.items():
    for r in rs:
        f = r['f']; key = f"{r['set']}|{tag}|{f}|{r['k']}"
        ch = [(k, v) for k, v in DUMPS.items() if k[0] == tag and k[1] <= f <= k[2]]
        if not ch: res[key] = 'not dumped'; cnt['not dumped'] += 1; continue
        (_, a, b), (A, Lg) = ch[0]; d = A['dump'].get(f)
        if d is None: res[key] = 'not dumped'; cnt['not dumped'] += 1; continue
        tm = truth(r); t3 = cv2.dilate(tm.astype(np.uint8), K7) > 0
        on = lambda m: (m & t3).sum() >= 10
        mv = uz(d['mv']); mvb = uz(d['mvb']); con = uz(d['con']) if 'con' in d else np.zeros((H, W), bool)
        s3 = [uz(x) for x in d['s3']]; s4 = [uz(x) for x in d['s4']]
        regs = [uz(x[1]) for x in d['regs']] + [uz(x) for x in d.get('s1', [])]
        bods = d['bodies']; bm = [uz(x['body']) for x in bods]
        veto = set(); VWHY = {}
        for l in (Lg['logs'] if Lg else []):
            m_ = re.match(rf'contra veto {f}/(\d+) ', l)
            if m_: veto.add(int(m_.group(1))); VWHY[int(m_.group(1))] = re.sub(r'[0-9.()]+', '#', l.split(': ', 1)[1].split(' fcon')[0])
        det = dict(mv=int((mv & t3).sum()), mvb=int((mvb & t3).sum()), con=int((con & t3).sum()), nreg=sum(on(x) for x in regs), s3=sum(on(x) for x in s3), s4=sum(on(x) for x in s4))
        hb = [i for i, m in enumerate(bm) if hitm(m, tm)]
        if not hb:
            if any(on(x) for x in regs): st = 'no body (fill failed)'
            elif det['mv'] >= 10 or det['con'] >= 10: st = 'no region (< RMIN / fit)'
            elif det['s3'] or det['s4']: st = 'S3/S4 only, not output'
            else: st = 'no evidence' + (' [bounded gain would seed]' if det['mvb'] >= 10 else '')
        else:
            strict = [i for i in hb if bods[i]['strict']]
            if not strict:
                st = 'body not strict'; det['tests'] = '+'.join(sorted(set(k for i in hb for k, v in bods[i]['tests'].items() if (k != 'still' and v is False) or (k == 'still' and v is True)))); TCNT[det['tests']] += 1
            elif all(i in veto for i in strict): st = 'con53 veto'; VCNT[VWHY.get(strict[0], '?')] += 1
            else:
                src = CB.objsrc(Lg) if Lg else {}; near = Lg and any(abs(g - f) <= 15 for g, v in Lg['frames'].items() for oi, _ in v if oi not in src)
                st = 'object, not covering (carry / onset)' if near else 'not linked (NSEED)'
        if st in ('no evidence', 'no body (fill failed)', 'no region (< RMIN / fit)') and (det['s3'] or det['s4']): st += ' [S3/S4 evidence, not output]'
        res[key] = st; cnt[st] += 1; r['det'] = det
json.dump(res, open(outj, 'w'))
print(cnt.most_common()); print('not strict, failing tests:', TCNT.most_common(8)); print('veto reasons:', VCNT.most_common(6))
