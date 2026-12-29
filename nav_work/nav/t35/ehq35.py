"""t35/ehq35.py SUF [TAGS]: EH hold frames of an arm: total, target visible & ON, visible & not ON (wrong place), target not visible."""
import sys, json, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
suf = sys.argv[1]; TAGS = sys.argv[2:] or [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
S = np.zeros(5, int)
for tag in TAGS:
    f = np.load(f'{N}/t35/sc/frames_{tag}_rp_{suf}_v19.npz'); vis, on = f['vis'].astype(bool), f['on'].astype(bool)
    eh = np.zeros(len(vis), bool)
    for l in open(f'{N}/t35/out/{tag}.trk_rp_{suf}.jsonl'):
        r = json.loads(l)
        if r['i'] < len(eh) and isinstance(r.get('tr'), list) and 'eh' in r['tr']: eh[r['i']] = True
    s = np.array([eh.sum(), (eh & vis & on).sum(), (eh & vis & ~on).sum(), (eh & ~vis).sum(), (eh & ~vis & on).sum()]); S += s
    if len(TAGS) <= 4: print(tag, s)
print(f'{suf}: EH frames {S[0]} | vis+ON {S[1]} | vis wrong {S[2]} | target not visible {S[3]} (of which ON = near the hidden target box {S[4]}, wrong {S[3]-S[4]})')
