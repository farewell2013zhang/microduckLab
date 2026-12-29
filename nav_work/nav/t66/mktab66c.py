"""t66/mktab66c.py (T66c round: NEW, T65s = reference, T66, T66c, T66bc; hits new/lost vs T65s; -> res/t66c_main_table.md) = t66/mktab66.py (= t65/mktab65.py with T65, T65s (T65 code with seeded k-means = hold66 all T66 flags off), T66, T66b; + hits vs T65, refl59 pooled; + held-region rows from res/hc_final_*.json): res/t64_main_table.md. Per final (untuned) set: false / major spill / minor spill / own shadow-reflection osh (mir) + refl59 /
segments found, hit frames (FRJ rows, yard: vm_hit) for NEW, T61e C12_S3+S4 (t61e/res/sets) and T62 C12_S3+S4 (t62/res/sets), all scored
with dsc61e / score61e; pooled totals (twin unseen + sim 5 domains (real without the dev s310 / s321) + yard y61) incl. major spill rate =
major spill frames / hit frames, and frames hit by T62 but not by T61e (and the reverse)."""
import json, collections
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'
SRC = {'NEW': None, 'T65s_C12_S3+S4': f'{N}/t66/res/sets', 'T66_C12_S3+S4': f'{N}/t66/res/sets', 'T66c_C12_S3+S4': f'{N}/t66/res/sets', 'T66bc_C12_S3+S4': f'{N}/t66/res/sets'}
V = list(SRC)
SETS = [('twin s282+s283 (unseen)', 'fresh59_cd'), ('sim seq', 'sim_seq'), ('sim held', 'sim_held'), ('sim real (nodev)', 'sim_realnodev'),
        ('sim photo_old', 'sim_photo_old'), ('sim photo_gen', 'sim_photo_gen')]
def ld(p):
    try: return json.load(open(p))
    except Exception: return None
def frj(k, v):
    d = ld(f'{SRC[v]}/frj_{k}_{v}.json')
    if not d: return None
    R = {}
    for di, t, f, h, mv, sp, fl, osh in d['rows']: R[(di, t, f)] = (h, sp)
    return R
pool = {v: collections.Counter() for v in V}; rows = ['| set | ' + ' | '.join(V) + ' |', '|' + '---|' * (1 + len(V))]
newhit = collections.defaultdict(collections.Counter); lost = collections.defaultdict(collections.Counter)
newhit65 = collections.defaultdict(collections.Counter); lost65 = collections.defaultdict(collections.Counter); LOSTL = collections.defaultdict(list)
def cell(d, hit): return f"{d['false']}/{d['spill_major']}/{d['spill_minor']}/{d['osh']}({d.get('mir', 0)})+{d['refl']}/{d['seg_found']} of {d['seg']}, hit {hit}"
for nm, k in SETS:
    r = [nm]; HF = {}
    for v in V[1:]:
        d = ld(f'{SRC[v]}/dsc_{k}_{v}.json'); R = frj(k, v)
        if d is None: r.append('-'); continue
        h1 = sum(x[0] for (di, t, f), x in R.items() if di == 1) if R else d['newc']['hit']
        h0 = sum(x[0] for (di, t, f), x in R.items() if di == 0) if R else d['refc']['hit']
        HF[v] = {(t, f) for (di, t, f), x in R.items() if di == 1 and x[0]} if R else set()
        if v == V[1]:
            r.insert(1, cell(d['refc'], h0)); q = d['refc']
            for c in ('false', 'spill_major', 'spill_minor', 'osh', 'mir', 'refl', 'seg_found', 'seg'): pool['NEW'][c] += q.get(c, 0)
            pool['NEW']['hit'] += h0
        r.append(cell(d['newc'], h1)); q = d['newc']
        for c in ('false', 'spill_major', 'spill_minor', 'osh', 'mir', 'refl', 'seg_found', 'seg'): pool[v][c] += q.get(c, 0)
        pool[v]['hit'] += h1
    for vv in V[2:]:
        if V[1] in HF and vv in HF: a, b = HF[V[1]], HF[vv]; newhit[vv][nm] = len(b - a); lost[vv][nm] = len(a - b)
        if 'T65_C12_S3+S4' in HF and vv in HF and vv != 'T65_C12_S3+S4':
            a, b = HF['T65_C12_S3+S4'], HF[vv]; newhit65[vv][nm] = len(b - a); lost65[vv][nm] = len(a - b); LOSTL[vv] += sorted(a - b)
    rows.append('| ' + ' | '.join(r) + ' |')
r = ['yard y61 (visits of 16)']; yh = {}
for v in V:
    d = ld(f"{SRC[v] or f'{N}/t61e/res/sets'}/score61_yard61_{v}.json")
    if not d: r.append('-'); continue
    r.append(f"{d['false_frames']}/{d['spill_major']}/{d['spill_minor']}/{d['osh_frames']}+{d['refl_frames']}/{d['seg_found']} of {d['seg']}, hit {d['vm_hit']}, visits {d['visits_found']}")
    for c, c2 in (('false', 'false_frames'), ('spill_major', 'spill_major'), ('spill_minor', 'spill_minor'), ('osh', 'osh_frames'), ('seg_found', 'seg_found'), ('seg', 'seg'), ('hit', 'vm_hit'), ('visits', 'visits_found')):
        pool[v][c] += d[c2]
rows.append('| ' + ' | '.join(r) + ' |')
out = ['# T66c final (untuned) main table (reference T65s)', '', 'Cells: false / major spill / minor spill / own shadow-reflection osh (mirror mir) + refl59 frames / segments found of N, hit frames',
       '(twin + sim hit frames from the FRJ dumps; yard hit = visible-moving animal frames hit).', ''] + rows
out += ['', '## Pooled (twin s282+s283 + sim 5 domains + yard y61)', '',
        '| variant | false | major spill | minor spill | own shadow/refl osh (mir) + refl59 | segments of 233 | yard visits of 16 | hit frames | major spill rate (major / hit, twin+sim) |', '|' + '---|' * 9]
for v in V:
    yd = ld(f"{SRC[v] or f'{N}/t61e/res/sets'}/score61_yard61_{v}.json"); yh = yd['vm_hit'] if yd else 0
    p = pool[v]; ts = p['hit'] - yh
    out.append(f"| {v} | {p['false']} | {p['spill_major']} | {p['spill_minor']} | {p['osh']} ({p['mir']}) + {p['refl']} | {p['seg_found']} of {p['seg']} | {p['visits']} | {p['hit']} (twin+sim {ts}, yard {yh}) | {p['spill_major']}/{ts} = {100 * p['spill_major'] / max(ts, 1):.1f} % |")
for vv in V[2:]:
    out += ['', f'Frames hit by {vv} but not by T65s (new) / by T65s but not by {vv} (lost), twin + sim: ' + ', '.join(f'{k} +{newhit[vv][k]} -{lost[vv][k]}' for k in newhit[vv]),
            f'total +{sum(newhit[vv].values())} -{sum(lost[vv].values())}']
for vv in V[3:]:
    out += ['', f'Frames hit by {vv} but not by T65 / by T65 but not by {vv} (lost vs T65), twin + sim: ' + ', '.join(f'{k} +{newhit65[vv][k]} -{lost65[vv][k]}' for k in newhit65[vv]),
            f'total +{sum(newhit65[vv].values())} -{sum(lost65[vv].values())}']

import glob, os
hc = []
for fn in (sum([glob.glob(f'{N}/t66/res/hc_final_{q}_*.json') for q in ('T65s', 'T66', 'T66c', 'T66bc')], [])):
    h = json.load(open(fn)); hc.append(f"| {os.path.basename(fn)[9:-5].replace('_', ' ')} | {h['held']} | {h['on']} | {h['hitmov']} | {h['wrong']} | {h['frames_wrong']} |")
if hc: out += ['', '## Held regions (held variants, every chunk frame, not only scored frames)', '', '| set | held regions | on target | on a moving target | WRONG (off target) | frames with a wrong held region |', '|---|---|---|---|---|---|'] + hc
txt = '\n'.join(out) + '\n'; open(f'{N}/t66/res/t66c_main_table.md', 'w').write(txt); print(txt)
