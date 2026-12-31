"""t72/falseall72.py (= t71/falseall71.py into t72/res); t70/falseall70.py V1 V2 ...: res/false_all.md from the ALLF score dumps res/fa/dsc_<set>_<V>.json (twin / sim) and res/sets/score61_yard61_FA_<V>.json."""
import json, sys, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t74/res'
VV = sys.argv[1:]
SETS = [('twin s282+s283', 'fresh59_cd'), ('sim seq', 'sim_seq'), ('sim held', 'sim_held'), ('sim real (nodev)', 'sim_realnodev'), ('sim photo_old', 'sim_photo_old'), ('sim photo_gen', 'sim_photo_gen')]
def cause(i): return 'confirmed' if i < 100000 else ('re-acquired' if i >= 300000 else 'held')
rows = ['| set | ' + ' | '.join(f'{v} false (windows) | {v} false_all | {v} extra' for v in VV) + ' |', '|' + '---|' * (1 + 3 * len(VV))]
pool = {v: [0, 0] for v in VV}; P2 = {v: [0, 0, 0, 0] for v in VV}; rows2 = ['| set | ' + ' | '.join(f'{v} false2 win | {v} false2_all | {v} spill2 win | {v} spill2_all' for v in VV) + ' |', '|' + '---|' * (1 + 4 * len(VV))]; extra = {v: [] for v in VV}; FAV = {}
for nm, k in SETS + [('yard y61', 'yard')]:
    r = [nm]; r2 = [nm]
    for v in VV:
        if k == 'yard':
            d = json.load(open(f'{D}/sets/score61_yard61_FA_{v}.json')); fid = collections.defaultdict(set)
            for t, f, i, inw in d['fids']: fid[(t, f)].add(i)
            fa = sorted(fid); win = {(t, f) for t, f, i, inw in d['fids'] if inw}
        else:
            d = json.load(open(f'{D}/fa/dsc_{k}_{v}.json')); fa = sorted({(t, f) for t, f in d['falsef']})
            win = {(t, f) for t, f in fa if f in set(d['evw'].get(t, []))}; fid = collections.defaultdict(set)
            for t, f, i, nn in d['fobj']: fid[(t, f)].add(i)
        nw, na = len(win), len(fa); pool[v][0] += nw; pool[v][1] += na
        if k == 'yard':
            f2 = {(t, f): w for t, f, w in d.get('false2f', [])}; s2 = {(t, f): w for t, f, w in d.get('spill2f', [])}
            q = [sum(f2.values()), len(f2), sum(s2.values()), len(s2)]
        else:
            ew = {t: set(x) for t, x in d['evw'].items()}; f2 = {tuple(x) for x in d.get('false2f', [])}; s2 = {tuple(x) for x in d.get('spill2f', [])}
            q = [sum(f in ew.get(t, ()) for t, f in f2), len(f2), sum(f in ew.get(t, ()) for t, f in s2), len(s2)]
        r2.append(' | '.join(map(str, q))); P2[v] = [x + y for x, y in zip(P2[v], q)]
        ex = [(nm, t, f, '+'.join(sorted({cause(i) for i in fid.get((t, f), [])})) or '?') for t, f in fa if (t, f) not in win]
        extra[v] += ex; r += [str(nw), str(na), str(len(ex))]
    rows.append('| ' + ' | '.join(r) + ' |'); rows2.append('| ' + ' | '.join(r2) + ' |')
rows.append('| **pooled** | ' + ' | '.join(f'**{pool[v][0]}** | **{pool[v][1]}** | **{pool[v][1] - pool[v][0]}**' for v in VV) + ' |')
out = ['# false_all (T70 item 4): false frames over ALL chunk frames vs inside the case windows only', '',
       'Same false-region rule as dsc61e / score69 (outline < 10 % on truth dilated 16 px; reflections refl59, own shadow / mirror osh and the yard',
       'neutral classes plant / leaf / plant shadow are not false). Twin / sim frames: pose ok and truth not clipped (as before). "false (windows)" = the',
       'frames of the old column recomputed by the same run; "extra" = false frames outside the windows. Cause = the output id of the false region(s):',
       'confirmed (detector, id < 100000), held (100000+), re-acquired (300000+).', ''] + rows + ['', '## Exclusive columns false2 / spill2 (user rule 2026-12-26)', '','false2 = false regions farther than max(16, 0.5 x truth bbox size) half px from the truth mask (a nearer false region counts as spill2, not false);','spill2 = spill blob or near-truth false region. "win" = inside the case windows (the old scored frames), "_all" = over all chunk frames.', ''] + rows2 + ['| **pooled** | ' + ' | '.join(' | '.join(map(str, P2[v])) for v in VV) + ' |', '']
for v in VV:
    c = collections.Counter(x[3] for x in extra[v])
    out += [f'## {v}: {len(extra[v])} extra false frames, by cause {dict(c)}', '']
    by = collections.defaultdict(list)
    for nm, t, f, cs in extra[v]: by[(nm, t, cs)].append(f)
    for (nm, t, cs), fs in sorted(by.items()):
        rr = []; a = b = fs[0]
        for f in fs[1:]:
            if f == b + 1: b = f
            else: rr.append(f'{a}-{b}' if b > a else str(a)); a = b = f
        rr.append(f'{a}-{b}' if b > a else str(a))
        out.append(f'- {nm} {t} [{cs}]: frames {", ".join(rr)} ({len(fs)})')
    out.append('')
open(f'{D}/false_all.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(rows))
json.dump({v: dict(false=pool[v][0], false_all=pool[v][1], false2=P2[v][0], false2_all=P2[v][1], spill2=P2[v][2], spill2_all=P2[v][3]) for v in VV}, open(f'{D}/fa/pooled.json', 'w'), indent=1)
