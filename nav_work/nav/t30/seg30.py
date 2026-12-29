"""t27/seg27.py SUF: lock segments (new tracker lock path, incl. following hold frames) by birth kind: net (tracker's own), chain (ACQ force),
mem (SHOLD memory force), other path prefixes (switch@/coast@...). Wrong-born = lock point not on target at birth. Prints counts and W frames."""
import sys, os, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; T27 = f"{N}/t30"; suf = sys.argv[1]
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
S = {}
for tag in TAGS:
    od = T27 if os.path.exists(f'{T27}/out/{tag}.trk_rp_{suf}.jsonl') else f'{N}/t29'; rows = [json.loads(l) for l in open(f'{od}/out/{tag}.trk_rp_{suf}.jsonl')]
    fz = np.load(f'{od}/sc/frames_{tag}_rp_{suf}_v19.npz'); trk, on = fz['trk'], fz['on']; n = len(trk)
    prevp = ''; prevst = ''
    i = 0
    while i < n:
        r = rows[i]
        if r['st'] == 'track' and not (isinstance(r['tr'], list) and r['tr'] and r['tr'][-1] == 'hold') and (prevst != 'track' or r['path'] != prevp):
            p = r['path']; pre = p.split('@')[0] if '@' in p else 'net'
            kind = pre
            if pre == 'mem':
                t = r['tr']; kind = t[-1] if (isinstance(t, list) and t and t[-1] in ('mem', 'chain')) else 'mem?'
            j = i
            while j + 1 < n and rows[j + 1]['st'] == 'track' and rows[j + 1]['path'] == p: j += 1
            seg = np.arange(i, j + 1); W = int((trk[seg] & ~on[seg]).sum()); right = bool(on[i])
            d = S.setdefault(kind, dict(n=0, wrong=0, Wwb=0, Wall=0, ON=0)); d['n'] += 1; d['wrong'] += int(not right); d['Wall'] += W
            d['Wwb'] += W if not right else 0; d['ON'] += int((trk[seg] & on[seg]).sum())
            prevp, prevst = p, 'track'; i = j + 1; continue
        prevp = r['path']; prevst = r['st']; i += 1
for k, d in sorted(S.items(), key=lambda x: -x[1]['Wwb']):
    print(f"{k:8s} locks {d['n']:5d} wrong-born {d['wrong']:5d}  W(wrong-born) {d['Wwb']:6d}  W(all) {d['Wall']:6d}  ON {d['ON']:6d}")
