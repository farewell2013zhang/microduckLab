"""t37/conf37.py: T37 estimate - confirmation delay: a lock is reported only after it has existed D s (first D s of every lock episode become
untracked; the tracker itself unchanged), alone and combined with the world-static gate (ws37, realistic pose, A 3 deg/s, B 0.08 m/s) and the
T29 nt4 frames (union: frame wrong in c3m3 removed if nt4 not wrong there). Also: how many frames have the target visible / not visible and the
false-lock rate per target-absent frame. Appends to res/sum37.md."""
import sys, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t37/res'; sys.path.insert(0, f'{N}/t36'); sys.path.insert(0, f'{N}/t18')
from fair36 import masks
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]; OUT = []
def P(s=''): print(s); OUT.append(s)
Z = {}
for t in TAGS:
    z = dict(np.load(f'{O}/fr37_{t}.npz')); z['W'] = z['trk'] & ~z['on']; z['fk'] = masks(z['vis'], z['speed'])[1]
    age = np.full(len(z['W']), -1.0); b = z['birth']; ok = b >= 0; age[ok] = z['sim_t'][ok] - z['sim_t'][b[ok]]; z['age'] = age
    f = np.load(f'{N}/t29/sc/frames_{t}_rp_nt4_v19.npz'); n = min(len(f['trk']), len(age)); nt = np.zeros(len(age), bool); nt[:n] = ~(f['trk'] & ~f['on'])[:n]; z['nt4ok'] = nt
    Z[t] = z
T = sum(int(z['trk'].sum()) for z in Z.values()); W = sum(int(z['W'].sum()) for z in Z.values())
NF = sum(len(z['W']) for z in Z.values()); NV = sum(int((~z['vis']).sum()) for z in Z.values()); NVW = sum(int((z['W'] & ~z['vis']).sum()) for z in Z.values())
ON = sum(int(z['on'].sum()) for z in Z.values())
P(f'\n## Target-absent false-lock rate\n\nall frames {NF}; target not visible {NV} ({100*NV/NF:.0f} % of all frames); wrong while not visible {NVW} = '
  f'{100*NVW/NV:.1f} % of target-absent frames. On-target frames {ON}. For AW/trk < 5 % at the same on frames W must be < {ON*5/95:.0f} '
  f'(now {W}): about {W/(ON*5/95):.0f}x fewer wrong frames.')
fk0 = sum(int(z['fk'].sum()) for z in Z.values()); fkon0 = sum(int((z['fk'] & z['on']).sum()) for z in Z.values())
P('\n## Confirmation delay (first D s of every lock unreported), alone / with nt4 removal\n')
P('| rule | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled |\n|---|---|---|---|---|---|---|')
for D in (0.0, 0.33, 0.67, 1.0, 2.0):
    for comb in ('alone', '+nt4'):
        if D == 0 and comb == 'alone': continue
        rw = ro = rf = Tn = Wn = 0; am = []
        for z in Z.values():
            d = z['trk'] & (z['age'] < D)
            if comb == '+nt4': d = d | (z['W'] & z['nt4ok'])   # nt4 frame-wise removal of c3m3 wrong frames (its own on losses not counted)
            rw += int((d & z['W']).sum()); ro += int((d & z['on']).sum()); rf += int((d & z['on'] & z['fk']).sum())
            tn = int((z['trk'] & ~d).sum()); wn = int((z['W'] & ~d).sum()); Tn += tn; Wn += wn; am.append(100 * wn / max(tn, 1))
        P(f'| D {D} s {comb} | {rw} ({100*rw/W:.1f}) | {ro} | {rf} | {100*Wn/Tn:.1f} | {np.mean(am):.1f} | {100*(fkon0-rf)/fk0:.1f} |')
open(f'{O}/sum37.md', 'a').write('\n'.join(OUT) + '\n')
