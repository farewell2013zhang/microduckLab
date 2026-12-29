"""t28/segl28.py SEEDS: online wrong-lock frames (tracked, not on target, truth v19) per lock birth kind (trust tag on the lock's first
tracked row: 'chain' / 'mem' (SHOLD) / net), per arm, summed over seeds. Rows runs/TAG.trk_live.jsonl aligned with truth/frames_TAG_live_v19.npz."""
import sys, json, numpy as np, collections
O = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t28'
S = [int(x) for x in sys.argv[1].split(',')]
for arm in ('t28b', 't28v'):
    W = collections.Counter(); ON = collections.Counter(); NL = collections.Counter(); NW = collections.Counter()
    for s in S:
        tag = f'{arm}_l_s{s}'; R = [json.loads(l) for l in open(f'{O}/runs/{tag}.trk_live.jsonl')]
        Q = np.load(f'{O}/truth/frames_{tag}_live_v19.npz'); n = min(len(R), len(Q['trk']))
        cur = None; kind = None; first = True
        for i in range(n):
            r = R[i]; lid = r.get('id') if r.get('st') == 'track' else None
            if lid is None: cur = None; continue
            if lid != cur:
                cur = lid; t = r.get('tr'); kind = t[3] if isinstance(t, list) and len(t) > 3 and isinstance(t[3], str) else str(r.get('path', ''))[:3]
                born_on = bool(Q['on'][i]); NL[kind] += 1; NW[kind] += (not born_on)
            if Q['trk'][i]:
                if Q['on'][i]: ON[kind] += 1
                else: W[kind] += 1
    print(arm, 'kind: locks / born-off / wrong frames / on frames')
    for k in sorted(NL, key=lambda k: -W[k]): print(f'  {k:8s} {NL[k]:5d} {NW[k]:5d} {W[k]:6d} {ON[k]:6d}')
