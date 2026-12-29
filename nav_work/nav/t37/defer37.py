"""t37/defer37.py: T37 estimate - deferred birth: a lock born while the camera turns >= X deg/s is not reported until the turn rate first
drops below Y deg/s inside the same lock (frames before become untracked; the lock is assumed to be the same one the tracker would find
then, i.e. optimistic for right AND wrong locks; a lock that ends before the turn settles is never reported). Appends to res/sum37.md."""
import sys, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t37/res'; sys.path.insert(0, f'{N}/t36'); sys.path.insert(0, f'{N}/t18')
from fair36 import masks
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]; OUT = []
def P(s=''): print(s); OUT.append(s)
Z = {}
for t in TAGS:
    z = dict(np.load(f'{O}/fr37_{t}.npz')); z['W'] = z['trk'] & ~z['on']; z['fk'] = masks(z['vis'], z['speed'])[1]; Z[t] = z
T = sum(int(z['trk'].sum()) for z in Z.values()); W = sum(int(z['W'].sum()) for z in Z.values())
fk0 = sum(int(z['fk'].sum()) for z in Z.values()); fkon0 = sum(int((z['fk'] & z['on']).sum()) for z in Z.values())
P('\n## Deferred birth during fast turns (lock not reported until the turn settles)\n')
P('| X / Y deg/s | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled |\n|---|---|---|---|---|---|---|')
for X, Y in ((60, 30), (60, 15), (90, 30), (45, 20)):
    rw = ro = rf = Tn = Wn = 0; am = []
    for z in Z.values():
        n = len(z['W']); d = np.zeros(n, bool); ep = z['ep']; i = 0
        while i < n:
            if ep[i] >= 0 and (i == 0 or ep[i - 1] != ep[i]):
                if z['rate'][i] >= X:
                    j = i
                    while j < n and ep[j] == ep[i] and z['rate'][j] >= Y: d[j] = True; j += 1
            i += 1
        d &= z['trk']
        rw += int((d & z['W']).sum()); ro += int((d & z['on']).sum()); rf += int((d & z['on'] & z['fk']).sum())
        tn = int((z['trk'] & ~d).sum()); wn = int((z['W'] & ~d).sum()); Tn += tn; Wn += wn; am.append(100 * wn / max(tn, 1))
    P(f'| {X} / {Y} | {rw} ({100*rw/W:.1f}) | {ro} | {rf} | {100*Wn/Tn:.1f} | {np.mean(am):.1f} | {100*(fkon0-rf)/fk0:.1f} |')
open(f'{O}/sum37.md', 'a').write('\n'.join(OUT) + '\n')
