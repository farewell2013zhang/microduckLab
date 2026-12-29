"""t32/ana32.py DIR: step-1 summary of chk32 outputs per net (S1 hold, S2 wrong-lock flag, S3 false alarm, cost)."""
import sys, json, glob, collections, numpy as np
D = sys.argv[1]; SFX = sys.argv[2] if len(sys.argv) > 2 else ''
R = collections.defaultdict(list)
for f in sorted(f for f in glob.glob(f'{D}/*.jsonl') if any(f.endswith(f'_{n}{SFX}.jsonl') for n in ('surface', 'be7f', 'none'))):
    for l in open(f): r = json.loads(l); R[r['net']].append(r)
pc = lambda a, b: '%d/%d (%.0f%%)' % (a, b, 100 * a / max(b, 1))
for net, rs in R.items():
    print(f'== net {net}: {len(rs)} checks, {len(set(r["tag"] for r in rs))} recs')
    for kind, seed in (('S1', 'truth'), ('S1', 'h2'), ('S2', 'h2'), ('S3', 'h2')):
        q = [r for r in rs if r['kind'] == kind and r['seed'] == seed]
        if not q: continue
        oc = collections.Counter(r['oc'] for r in q)
        hold = sum(1 for r in q if r['oc'] in ('still', 'mov') and (r['ov_truth'] or 0) >= 0.5)
        line = f'  {kind}/{seed} n={len(q)} outcomes {dict(oc)}'
        if kind == 'S1':
            sm = [r for r in q if r['tpx'] <= 40000]
            hs = sum(1 for r in sm if r['oc'] in ('still', 'mov') and (r['ov_truth'] or 0) >= 0.5)
            line += f' | held on truth (ov>=0.5) {pc(hold, len(q))}; truth<=40k px {pc(hs, len(sm))}'
            if seed == 'h2': line += f'; h2 on at end {sum(r["h2_on"] for r in q)}'
        if kind == 'S2': line += f' | flags "no mover here" (still/seg_fail) {pc(oc["still"] + oc["seg_fail"], len(q))}; on truth {sum(1 for r in q if (r["ov_truth"] or 0) >= 0.5)}'
        if kind == 'S3': line += f' | false alarm (still/seg_fail) {pc(oc["still"] + oc["seg_fail"], len(q))}; mov & on truth {sum(1 for r in q if r["oc"] == "mov" and (r["ov_truth"] or 0) >= 0.5)}'
        print(line)
    ms = np.array([m for r in rs for m in r['ms']]); ck = np.array([sum(r['ms']) for r in rs]) / 1000
    print(f'  ms/frame (P-core, 1 thread) med {np.median(ms):.0f} p90 {np.percentile(ms, 90):.0f}; check (WARM+K frames) med {np.median(ck):.1f} s p90 {np.percentile(ck, 90):.1f} s')
# --- added 12:30: S1/truth detail per net: hold by truth size bin, drop reasons, wrong (tracking but off truth)
for net, rs in R.items():
    q = [r for r in rs if r['kind'] == 'S1' and r['seed'] == 'truth']
    if not q: continue
    def cls(r):
        if r['oc'] == 'seg_fail': return 'seg_fail'
        if r['oc'] in ('still', 'mov'): return 'held' if (r['ov_truth'] or 0) >= 0.5 else 'wrong'
        return 'lost'
    out = []
    for lo, hi in ((0, 10000), (10000, 40000), (40000, 1e9)):
        b = [r for r in q if lo <= r['tpx'] < hi]; c = collections.Counter(cls(r) for r in b)
        out.append(f'{int(lo/1000)}-{"" if hi > 1e8 else int(hi/1000)}k n={len(b)} held {c["held"]} wrong {c["wrong"]} lost {c["lost"]} fail {c["seg_fail"]}')
    c = collections.Counter(cls(r) for r in q)
    print(f'S1T {net}: held {c["held"]} wrong {c["wrong"]} lost {c["lost"]} seg_fail {c["seg_fail"]} / {len(q)} | ' + ' ; '.join(out))
    print(f'    drops (lost): {dict(collections.Counter(r["drop"] for r in q if cls(r) == "lost"))}; held by mov/still: {dict(collections.Counter(r["oc"] for r in q if cls(r) == "held"))}')
