"""t34/dbg34.py ARM [TAGS]: per rec AW change vs c3m3 and, for the new AW frames of ARM, where the lock sat (static blob near? lock id start)."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
arm = sys.argv[1]
tags = sys.argv[2:] or [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
for t in tags:
    B = np.load(f'{N}/t29/sc/frames_{t}_rp_c3c_v19.npz'); A = np.load(f'{N}/t34/sc/frames_{t}_rp_{arm}_v19.npz')
    wa = A['trk'] & ~A['on']; wb = B['trk'] & ~B['on']
    S = {r['i']: r['s'] for r in map(json.loads, open(f'{N}/t34/out/{t}.sm_rp_{arm}.jsonl'))}
    def near(i, u, v):
        ss = S.get(i - (i % 2)) or S.get(i - (i % 2) - 2) or []
        return any(s[5] - 10 <= u <= s[7] + 10 and s[6] - 10 <= v <= s[8] + 10 for s in ss)
    bon = sum(near(i, B['u'][i], B['v'][i]) for i in np.nonzero(wb)[0])
    aon = sum(near(i, A['u'][i], A['v'][i]) for i in np.nonzero(wa)[0])
    lostkept = int((B['on'] & B['vis'] & ~A['on']).sum()); gainkept = int((A['on'] & A['vis'] & ~B['on']).sum())
    print(t, 'AW base', int(wb.sum()), 'arm', int(wa.sum()), '| base AW on static-marked blob', bon, '| arm AW on static blob', aon,
          '| only-arm AW', int((wa & ~wb).sum()), 'only-base AW', int((wb & ~wa).sum()), '| on lost', lostkept, 'gained', gainkept)
