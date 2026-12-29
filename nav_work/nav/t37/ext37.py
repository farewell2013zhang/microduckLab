"""t37/ext37.py: extra T37 estimates (appends to res/sum37.md): combined oracles, birth turn-rate gate (episodes born above X deg/s
dropped whole = upper bound of the cost; a delayed birth would catch part of the right ones later), hold frames, evidence while not visible."""
import sys, collections, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t37/res'; sys.path.insert(0, f'{N}/t37')
import sum37 as S   # recomputes Z (prints its tables again; output of this script starts at '## Extra')
Z = S.Z; T = S.T; W = S.W; OUT = []


def P(s=''):
    print(s); OUT.append(s)
fk0 = sum(int(z['fk'].sum()) for z in Z.values()); fkon0 = sum(int((z['fk'] & z['on']).sum()) for z in Z.values())


def drop(name, f):
    rw = ro = rf = Tn = Wn = 0; am = []
    for t, z in Z.items():
        d = z['trk'] & f(z); rw += int((d & z['W']).sum()); ro += int((d & z['on']).sum()); rf += int((d & z['on'] & z['fk']).sum())
        tn = int((z['trk'] & ~d).sum()); wn = int((z['W'] & ~d).sum()); Tn += tn; Wn += wn; am.append(100 * wn / max(tn, 1))
    P(f'| {name} | {rw} ({100*rw/W:.1f}) | {ro} | {rf} | {100*Wn/Tn:.1f} | {np.mean(am):.1f} | {100*(fkon0-rf)/fk0:.1f} | {100*Tn/T:.1f} |')


P('\n## Extra: combined oracles and simple gates (frames dropped become untracked)\n')
P('| removed | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled | trk kept % |\n|---|---|---|---|---|---|---|---|')
drop('oracle: all W while target not visible', lambda z: z['W'] & ~z['vis'])
drop('oracle: all tracking while target not visible (W and on)', lambda z: ~z['vis'])
drop('oracle: all W while target behind/out of view', lambda z: z['W'] & np.isin(z['vr'], (1, 2)))
drop('oracle: born-wrong W', lambda z: z['W'] & ~z['onbefore'])
drop('oracle: slid W', lambda z: z['W'] & z['onbefore'])
drop('oracle: chain-route W', lambda z: z['W'] & (z['kind'] == 'chain'))
drop('oracle: hold W', lambda z: z['W'] & z['hold'])
drop('oracle: W segments >= 1 s', lambda z: np.isin(np.arange(len(z['W'])), [i for s in z['segs'] if s['n'] >= 15 for i in range(s['s'], s['e'] + 1)]))
for X in (30, 60, 90, 120):
    drop(f'gate: episodes born at turn >= {X} deg/s (whole lock dropped)', lambda z, X=X: (z['ep'] >= 0) & (z['rate'][np.maximum(z['birth'], 0)] >= X))
for X in (60, 90):
    drop(f'gate: chain-route episodes born at turn >= {X} deg/s', lambda z, X=X: (z['ep'] >= 0) & (z['kind'] == 'chain') & (z['rate'][np.maximum(z['birth'], 0)] >= X))
    drop(f'gate: any tracked frame while turn >= {X} deg/s', lambda z, X=X: z['rate'] >= X)


def hold_turned(z, lim=22.5):
    out = np.zeros(len(z['W']), bool); acc = 0.0
    for i in range(len(out)):
        if z['hold'][i] and z['trk'][i]:
            acc += z['rate'][i] / 15.0; out[i] = acc > lim
        else: acc = 0.0
    return out
drop('gate: hold rows after the camera turned > 22.5 deg since the hold began', hold_turned)


# hold: turned since hold start (world yaw of the hold point leaves the image half-width 22.5 deg)
P('\n## Extra: hold rows\n')
hw = sum(int((z['W'] & z['hold']).sum()) for z in Z.values()); ho = sum(int((z['on'] & z['hold']).sum()) for z in Z.values())
hf = sum(int((z['on'] & z['hold'] & z['fk']).sum()) for z in Z.values())
P(f'hold rows: wrong {hw}, on target {ho} (fk-on {hf}); wrong hold rows by visibility: ' +
  str({S.VR[k]: int(sum(((z["W"] & z["hold"]) & (z["vr"] == k)).sum() for z in Z.values())) for k in range(5)}))
# evidence while not visible
P('\n## Extra: net evidence on wrong frames\n')
for lab, m in (('W, target not visible', lambda z: z['W'] & ~z['vis']), ('W, target visible', lambda z: z['W'] & z['vis']), ('on target', lambda z: z['on'])):
    n = sum(int(m(z).sum()) for z in Z.values()); s = sum(int((m(z) & (z['sup'] > 0)).sum()) for z in Z.values())
    a = sum(int((m(z) & z['anyb']).sum()) for z in Z.values()); r = np.concatenate([z['rate'][m(z)] for z in Z.values()])
    P(f'- {lab}: {n} frames; net px in lock box {100*s/n:.0f} %; any raw blob in frame {100*a/n:.0f} %; camera turn now median {np.median(r):.0f} deg/s, >=60: {100*(r>=60).mean():.0f} %')
open(f'{O}/sum37.md', 'a').write('\n'.join(OUT) + '\n')
