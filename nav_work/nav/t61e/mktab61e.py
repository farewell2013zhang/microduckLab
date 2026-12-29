"""t61e/mktab61e.py: res/t61e_main_table.md: per set false / major spill / minor spill / own shadow+reflection (osh incl. the mir61e mirror
class + refl59) / segments found for NEW, T61c C12_S3_m1, T61d and T61e variants, all scored with dsc61e / score61e; plus the spill-rate
table (major spill frames per hit frame, per found segment, and on frames hit by both NEW and the variant) from the FRJ dumps."""
import json, collections
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61e'
V = ['T61c_C12_S3_m1', 'T61d_C12_S3', 'T61d_C12_S4', 'T61d_C12_S3+S4', 'T61e_C12_S3', 'T61e_C12_S4', 'T61e_C12_S3+S4']
SETS = [('twin s282+s283 (unseen)', 'fresh59_cd'), ('sim seq', 'sim_seq'), ('sim held', 'sim_held'), ('sim real (nodev)', 'sim_realnodev'),
        ('sim photo_old', 'sim_photo_old'), ('sim photo_gen', 'sim_photo_gen')]
POOLSETS = [k for _, k in SETS]
def ld(p):
    try: return json.load(open(p))
    except Exception: return None
def c(d): return f"{d['false']}/{d['spill_major']}/{d['spill_minor']}/{d['osh']}({d.get('mir', 0)})+{d['refl']}/{d['seg_found']} of {d['seg']}"
rows = ['| set | NEW | ' + ' | '.join(V) + ' |', '|' + '---|' * (2 + len(V))]; pool = {}
def add(k, d, yard=False):
    p = pool.setdefault(k, dict(false=0, spill_major=0, spill_minor=0, osh=0, seg_found=0, seg=0))
    for q in p: p[q] += d[{'false': 'false_frames', 'osh': 'osh_frames'}.get(q, q) if yard else q]
for nm, k in SETS:
    r = [nm]; d0 = None
    for v in V:
        d = ld(f'{D}/res/sets/dsc_{k}_{v}.json')
        if d0 is None and d: d0 = d; r.insert(1, c(d['refc']))
        r.append(c(d['newc']) if d else '-')
        if d: add(v, d['newc'])
    if d0: add('NEW', d0['refc'])
    if d0 is None: r.insert(1, '-')
    rows.append('| ' + ' | '.join(r) + ' |')
def y(d): return f"{d['false_frames']}/{d['spill_major']}/{d['spill_minor']}/{d['osh_frames']}+{d['refl_frames']}/{d['seg_found']} of {d['seg']} visits {d['visits_found']}/{d['visits']}"
r = ['yard y61']
for v in ['NEW'] + V:
    d = ld(f'{D}/res/sets/score61_yard61_{v}.json'); r.append(y(d) if d else '-')
    if d: add(v, d, True)
rows.append('| ' + ' | '.join(r) + ' |')
rows += ['', 'Pooled (twin unseen s282+s283 + sim 5 domains + yard y61): false / major spill / minor spill / own shadow-reflection (osh) / segments found:']
for k, p in pool.items(): rows.append(f"- {k}: {p['false']} / {p['spill_major']} / {p['spill_minor']} / {p['osh']} / {p['seg_found']} of {p['seg']}")
# spill rate (item 1)
rows += ['', 'Spill rate (twin + sim sets; yard has 0 major spill for every variant): major spill frames / hit frames, per found segment, and on frames hit by BOTH NEW and the variant (NEW / variant)', '',
         '| set | variant | NEW spill/hit | var spill/hit | NEW spill per found seg | var spill per found seg | both-hit frames | NEW spill on both-hit | var spill on both-hit | var spill on frames NEW does not hit |', '|' + '---|' * 10]
PT = collections.defaultdict(lambda: collections.Counter())
for nm, k in SETS:
    for v in ('T61d_C12_S3', 'T61e_C12_S3'):
        d = ld(f'{D}/res/sets/frj_{k}_{v}.json')
        if not d: continue
        R = {(di, t, f): (h, sp) for di, t, f, h, mv, sp, fl, osh in d['rows']}
        sg = collections.Counter(); [sg.update({di: fnd}) for di, t, a, b, fnd in d['segs']]
        q = collections.Counter()
        for (di, t, f), (h, sp) in R.items():
            q[f'hit{di}'] += h; q[f'sp{di}'] += sp == 'major'
            if di == 1:
                h0, sp0 = R.get((0, t, f), (0, ''))
                if h and h0: q['both'] += 1; q['sp0b'] += sp0 == 'major'; q['sp1b'] += sp == 'major'
                if not h0: q['sp1n'] += sp == 'major'
        q['seg0'], q['seg1'] = sg[0], sg[1]; PT[v].update(q)
        pr = lambda a, b: f'{a}/{b} = {100 * a / max(b, 1):.1f} %'
        rows.append(f"| {nm} | {v} | {pr(q['sp0'], q['hit0'])} | {pr(q['sp1'], q['hit1'])} | {q['sp0'] / max(q['seg0'], 1):.2f} | {q['sp1'] / max(q['seg1'], 1):.2f} | {q['both']} | {pr(q['sp0b'], q['both'])} | {pr(q['sp1b'], q['both'])} | {q['sp1n']} |")
for v, q in PT.items():
    pr = lambda a, b: f'{a}/{b} = {100 * a / max(b, 1):.1f} %'
    rows.append(f"| POOLED | {v} | {pr(q['sp0'], q['hit0'])} | {pr(q['sp1'], q['hit1'])} | {q['sp0'] / max(q['seg0'], 1):.2f} | {q['sp1'] / max(q['seg1'], 1):.2f} | {q['both']} | {pr(q['sp0b'], q['both'])} | {pr(q['sp1b'], q['both'])} | {q['sp1n']} |")
txt = 'Cells: false / major spill / minor spill / own shadow-reflection osh (of which mirror-class mir) + refl59 frames / segments found of N (all re-scored with dsc61e / score61e)\n\n' + '\n'.join(rows) + '\n'
open(f'{D}/res/t61e_main_table.md', 'w').write(txt); print(txt)
