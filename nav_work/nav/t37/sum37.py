"""t37/sum37.py: tables for T37 from res/fr37_TAG.npz (ana37.py). Prints markdown, writes res/sum37.md, res/sum37.json, res/seg37.json.
Primary class of a wrong frame W (= trk & ~on), first match:
  near      lock within 40 px of the truth box or ray hit within 0.5 m of the target (slide / part / shadow-reflection of the target)
  hold      row tr == ['hold'] (SHOLD blind hold of a stopped target that is no longer where the lock is)
  longchain lock on a raw-net false blob whose chain is >= 23 net frames (~3 s; still object the net keeps firing on)
  floor_e   floor under the lock point, box spans floor + another surface (floor/wall or floor/object boundary)
  floor     floor (plain)
  wall      wall (incl. wall edges)
  object    furniture / landmark / prop / mirror
  none      ray hits nothing / no lock point
Oracle removal: those frames become untracked: AW/trk = (W - Wc) / (T - Wc), pooled and mean over recordings."""
import sys, json, collections, numpy as np
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; O = f'{N}/t37/res'
sys.path.insert(0, f'{N}/t36'); sys.path.insert(0, f'{N}/t18')
from fair36 import masks
TAGS = [f'{a}_l_s{s}' for a in ('t9b', 't9f1', 't9f2', 't9f12') for s in (37, 39, 42)]
PC = ['near', 'hold', 'longchain', 'floor_e', 'floor', 'wall', 'object', 'none']
VR = ['visible', 'behind', 'outview', 'occluded', 'unknown']
OUT = []


def P(s=''):
    print(s); OUT.append(s)


def load(tag):
    z = dict(np.load(f'{O}/fr37_{tag}.npz', allow_pickle=True)); W = z['trk'] & ~z['on']; n = len(W)
    pc = np.array([''] * n, dtype=object)
    for i in np.nonzero(W)[0]:
        s = int(z['surf'][i])
        if z['near'][i]: c = 'near'
        elif z['hold'][i]: c = 'hold'
        elif z['chl'][i] >= 23: c = 'longchain'
        elif s == 1: c = 'floor_e' if z['edge'][i] else 'floor'
        elif s == 2: c = 'wall'
        elif s in (3, 4, 5): c = 'object'
        else: c = 'none'
        pc[i] = c
    z['pc'] = pc; z['W'] = W
    k3, fk, fk2, mov = masks(z['vis'], z['speed']); z['fk'] = fk
    # wrong segments (maximal W runs inside one lock episode)
    segs = []; i = 0
    while i < n:
        if W[i]:
            j = i
            while j + 1 < n and W[j + 1] and z['ep'][j + 1] == z['ep'][i]: j += 1
            b = int(z['birth'][i]); cl = collections.Counter(pc[i:j + 1]).most_common(1)[0][0]
            segs.append(dict(tag=tag, s=i, e=j, n=j - i + 1, start='slid' if z['onbefore'][i] else 'born_wrong', kind=str(z['kind'][i]),
                             turn_birth=float(z['rate'][b]), turn_start=float(z['rate'][i]), cls=cl, vis=float(z['vis'][i:j + 1].mean()),
                             seen0=float(z['seen'][i])))
            i = j + 1
        else: i += 1
    z['segs'] = segs
    return z


Z = {t: load(t) for t in TAGS}
T = sum(int(z['trk'].sum()) for z in Z.values()); W = sum(int(z['W'].sum()) for z in Z.values())
P(f'# T37 c3m3 wrong-lock breakdown (twin, 12 tuning recs)\n\ntracked {T}, wrong {W} = {100*W/T:.1f} % of tracked (pooled); per-rec mean AW/trk '
  f"{np.mean([100*z['W'].sum()/z['trk'].sum() for z in Z.values()]):.1f} %\n")


def tab(title, key, labels=None):
    """key(z) -> array of labels over all frames (only W frames counted)"""
    c = collections.Counter(); per = {}
    for t, z in Z.items():
        lab = key(z); cc = collections.Counter(lab[z['W']].tolist()); c.update(cc); per[t] = cc
    labels = labels or [k for k, _ in c.most_common()]
    P(f'\n## {title}\n\n| class | W frames | % of W | % of tracked | oracle AW/trk pooled | oracle AW/trk rec-mean |\n|---|---|---|---|---|---|')
    res = {}
    for k in labels:
        if c[k] == 0: continue
        orp = 100 * (W - c[k]) / (T - c[k])
        orm = np.mean([100 * (z['W'].sum() - per[t][k]) / max(z['trk'].sum() - per[t][k], 1) for t, z in Z.items()])
        P(f'| {k} | {c[k]} | {100*c[k]/W:.1f} | {100*c[k]/T:.1f} | {orp:.1f} | {orm:.1f} |'); res[str(k)] = dict(n=c[k], pW=100 * c[k] / W, orp=orp, orm=orm)
    return res


J = {}
J['primary'] = tab('Primary class (what the lock is on)', lambda z: z['pc'], PC)
J['vis'] = tab('Target visibility', lambda z: np.array(VR)[z['vr']], VR)
J['kind'] = tab('Lock birth route', lambda z: z['kind'])
J['start'] = tab('How the wrong lock started', lambda z: np.where(z['onbefore'], 'slid', 'born_wrong'))
J['surface'] = tab('Surface under the lock point (ray cast; all W)', lambda z: np.array(['none', 'floor', 'wall', 'furniture', 'prop', 'mirror'])[z['surf']]
                   + np.where(z['edge'], '+edge', ''))
J['net'] = tab('Net support under the lock (latest net frame)', lambda z: np.where(z['chl'] >= 23, 'false blob, chain>=23', np.where(z['chain'] >= 0, 'false blob, chain<23',
               np.where(z['sup'] > 0, 'net px in box (no false blob: target-adjacent)', 'no net px in box'))))
J['seen'] = tab('Time since the target was last visible', lambda z: np.select([z['vis'], z['seen'] <= 2, z['seen'] <= 5, z['seen'] <= 10, z['seen'] <= 30],
                ['visible now', '<=2 s', '2-5 s', '5-10 s', '10-30 s'], '>30 s / never'), ['visible now', '<=2 s', '2-5 s', '5-10 s', '10-30 s', '>30 s / never'])


def birth_turn(z):
    r = z['rate'][np.maximum(z['birth'], 0)]
    return np.select([r < 10, r < 30, r < 60], ['<10 deg/s', '10-30', '30-60'], '>=60')
J['turn'] = tab('Camera turn rate at lock birth', birth_turn, ['<10 deg/s', '10-30', '30-60', '>=60'])
# camera turn rate at birth for right locks (reference)
br = collections.Counter(); bw = collections.Counter()
for z in Z.values():
    for e in np.unique(z['ep'][z['ep'] >= 0]):
        idx = np.nonzero(z['ep'] == e)[0]; b = idx[0]; r = z['rate'][b]; lab = '<10' if r < 10 else '10-30' if r < 30 else '30-60' if r < 60 else '>=60'
        (br if z['on'][b] else bw)[lab] += 1
P(f'\nlock births (episodes) by turn rate at birth: born on target {dict(br)}; born off target {dict(bw)}')

# cross tabs
def xtab(title, ka, kb):
    c = collections.Counter()
    for z in Z.values():
        a = ka(z)[z['W']]; b = kb(z)[z['W']]; c.update(zip(a.tolist(), b.tolist()))
    A = sorted(set(k[0] for k in c), key=lambda x: -sum(v for k, v in c.items() if k[0] == x)); B = sorted(set(k[1] for k in c), key=lambda x: -sum(v for k, v in c.items() if k[1] == x))
    P(f'\n## {title} (% of W)\n\n| | ' + ' | '.join(B) + ' | all |\n|' + '---|' * (len(B) + 2))
    for a in A: P(f'| {a} | ' + ' | '.join(f'{100*c[(a, b)]/W:.1f}' for b in B) + f' | {100*sum(c[(a, b)] for b in B)/W:.1f} |')
xtab('Primary class x visibility', lambda z: z['pc'], lambda z: np.array(VR)[z['vr']])
xtab('Primary class x birth route', lambda z: z['pc'], lambda z: z['kind'])
xtab('Primary class x start', lambda z: z['pc'], lambda z: np.where(z['onbefore'], 'slid', 'born_wrong'))
xtab('Birth route x visibility', lambda z: z['kind'], lambda z: np.array(VR)[z['vr']])

# segments
S = [s for z in Z.values() for s in z['segs']]; L = np.array([s['n'] for s in S]); Ls = np.sort(L)[::-1]
P(f'\n## Wrong segments (maximal wrong runs within one lock)\n\n{len(S)} segments; length frames median {np.median(L):.0f}, p75 {np.percentile(L, 75):.0f}, '
  f'p90 {np.percentile(L, 90):.0f}, max {L.max()}')
for thr in (15, 45, 150):
    P(f'- segments >= {thr/15:.0f} s: {int((L >= thr).sum())} ({100*(L >= thr).mean():.1f} % of segments) carry {100*L[L >= thr].sum()/L.sum():.1f} % of W')
for q in (10, 20, 50):
    k = max(1, int(round(len(Ls) * q / 100))); P(f'- longest {q} % of segments ({k}) carry {100*Ls[:k].sum()/L.sum():.1f} % of W')
P(f'- longest 30 segments carry {100*Ls[:30].sum()/L.sum():.1f} % of W')
c = collections.Counter(); cn = collections.Counter()
for s in S: c[(s['start'], s['cls'])] += s['n']; cn[s['start']] += s['n']
P('- W by segment start: ' + ', '.join(f'{k} {100*v/W:.1f} %' for k, v in cn.items()))
json.dump(sorted(S, key=lambda s: -s['n']), open(f'{O}/seg37.json', 'w'))
P('\nlongest 15 segments:\n\n| tag | frames | n | start | route | class | vis share | turn@birth | seen at start s |\n|---|---|---|---|---|---|---|---|---|')
for s in sorted(S, key=lambda s: -s['n'])[:15]:
    P(f"| {s['tag']} | {s['s']}-{s['e']} | {s['n']} | {s['start']} | {s['kind']} | {s['cls']} | {s['vis']:.2f} | {s['turn_birth']:.0f} | {min(s['seen0'], 999):.1f} |")

# tracked frames with target not visible
nv = sum(int((z['trk'] & ~z['vis']).sum()) for z in Z.values()); nvw = sum(int((z['W'] & ~z['vis']).sum()) for z in Z.values())
P(f'\n## Target not visible\n\ntracked frames while the target is NOT visible: {nv} = {100*nv/T:.1f} % of tracked; of these wrong {nvw} ({100*nvw/max(nv,1):.1f} %); '
  f'= {100*nvw/W:.1f} % of W')

# earlier attempts: which c3m3 wrong frames they remove, by primary class
ARMS = [('T28 s3 chain gate', 't28/sc', 's3'), ('T29 tof', 't29/sc', 'tof'), ('T29 nt4 noise unit', 't29/sc', 'nt4'), ('T34 tv5 static memory', 't34/sc', 'tv5'),
        ('T30 d4', 't30/sc', 'd4')]
P('\n## Earlier attempts: share of each c3m3 wrong class that is no longer wrong in the arm (frame-wise), + new wrong frames\n')
P('| arm | ' + ' | '.join(PC) + ' | all removed | new W | AW/trk pooled |\n|' + '---|' * (len(PC) + 4))
J['arms'] = {}
for lab, d, a in ARMS:
    rem = collections.Counter(); tot = collections.Counter(); new = 0; Ta = Wa = 0
    for t, z in Z.items():
        f = np.load(f'{N}/{d}/frames_{t}_rp_{a}_v19.npz'); n = min(len(f['trk']), len(z['W']))
        wa = (f['trk'] & ~f['on']).astype(bool)[:n]; w0 = z['W'][:n]; pc = z['pc'][:n]
        for k in PC: tot[k] += int((w0 & (pc == k)).sum()); rem[k] += int((w0 & (pc == k) & ~wa).sum())
        new += int((wa & ~w0).sum()); Ta += int(f['trk'].sum()); Wa += int(wa.sum())
    R = sum(rem.values())
    P(f'| {lab} | ' + ' | '.join(f'{100*rem[k]/max(tot[k],1):.0f} % ({rem[k]})' for k in PC) + f' | {R} ({100*R/W:.1f} %) | {new} | {100*Wa/Ta:.1f} |')
    J['arms'][lab] = dict(rem=dict(rem), new=new, aw=100 * Wa / Ta)


# no lock without motion evidence
def since_support(z, thr):
    n = len(z['W']); out = np.full(n, 0.0); last = None; ep = -2
    t = z['sim_t']
    for i in range(n):
        if not z['trk'][i]: ep = -2; continue
        if z['ep'][i] != ep: ep = z['ep'][i]; last = t[i]   # birth counts as evidence (a lock is born on a net blob)
        if z['netf'][i] and z['sup'][i] >= thr: last = t[i]
        out[i] = t[i] - last
    return out


def since_any(z):
    n = len(z['W']); out = np.full(n, 1e9); last = None; t = z['sim_t']
    for i in range(n):
        if z['anyb'][i]: last = t[i]
        if last is not None: out[i] = t[i] - last
    return out
P('\n## No lock without motion evidence (frames become untracked; fk = fair keep, t36/fair36.py)\n')
P('| rule | k s | W removed (% of W) | on removed | fk-on removed | AW/trk pooled | AW/trk rec-mean | fk pooled | trk kept % |\n|---|---|---|---|---|---|---|---|---|')
fk0 = sum(int(z['fk'].sum()) for z in Z.values()); fkon0 = sum(int((z['fk'] & z['on']).sum()) for z in Z.values())
P(f'| base c3m3 | - | 0 | 0 | 0 | {100*W/T:.1f} | {np.mean([100*z["W"].sum()/z["trk"].sum() for z in Z.values()]):.1f} | {100*fkon0/fk0:.1f} | 100 |')
J['noev'] = []
for rule in ('lock px>0', 'lock px>=30', 'any blob in frame'):
    cache = {}
    for t, z in Z.items():
        cache[t] = since_any(z) if rule.startswith('any') else since_support(z, 1 if rule == 'lock px>0' else 30)
    for k in (0.5, 1.0, 2.0, 3.0, 5.0):
        rw = ro = rf = 0; Tn = Wn = 0; am = []
        for t, z in Z.items():
            drop = z['trk'] & (cache[t] > k)
            rw += int((drop & z['W']).sum()); ro += int((drop & z['on']).sum()); rf += int((drop & z['on'] & z['fk']).sum())
            tn = int((z['trk'] & ~drop).sum()); wn = int((z['W'] & ~drop).sum()); Tn += tn; Wn += wn; am.append(100 * wn / max(tn, 1))
        P(f'| {rule} | {k} | {rw} ({100*rw/W:.1f}) | {ro} | {rf} | {100*Wn/Tn:.1f} | {np.mean(am):.1f} | {100*(fkon0-rf)/fk0:.1f} | {100*Tn/T:.1f} |')
        J['noev'].append(dict(rule=rule, k=k, rw=rw, ro=ro, rf=rf, aw=100 * Wn / Tn, awm=float(np.mean(am)), fk=100 * (fkon0 - rf) / fk0))
json.dump(J, open(f'{O}/sum37.json', 'w'), indent=1, default=float)
open(f'{O}/sum37.md', 'w').write('\n'.join(OUT) + '\n')
