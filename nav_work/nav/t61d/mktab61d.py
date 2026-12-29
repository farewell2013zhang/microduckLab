"""t61d/mktab61d.py: res/t61d_main_table.md: per set false / major spill / minor spill / own shadow+reflection (osh new class + refl59) /
segments found for NEW, T61b C12_S3+pf, T61c C12_S3_m1 and the T61d variants, all scored with dsc61d / score61d (same own-shadow rule)."""
import json
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61d'
V = ['T61b_C12_S3_pf', 'T61c_C12_S3_m1', 'T61d_C12_S3', 'T61d_C12_S4', 'T61d_C12_S3+S4']
SETS = [('twin s282+s283 (unseen)', 'fresh59_cd'), ('sim seq', 'sim_seq'), ('sim held', 'sim_held'), ('sim real (nodev)', 'sim_realnodev'),
        ('sim photo_old', 'sim_photo_old'), ('sim photo_gen', 'sim_photo_gen')]
POOLSETS = ['fresh59_cd', 'sim_seq', 'sim_held', 'sim_realnodev', 'sim_photo_old', 'sim_photo_gen']
def ld(p):
    try: return json.load(open(p))
    except Exception: return None
def c(d): return f"{d['false']}/{d['spill_major']}/{d['spill_minor']}/{d['osh']}+{d['refl']}/{d['seg_found']} of {d['seg']}"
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
        if d and k in POOLSETS: add(v, d['newc'])
    if d0 and k in POOLSETS: add('NEW', d0['refc'])
    if d0 is None: r.insert(1, '-')
    rows.append('| ' + ' | '.join(r) + ' |')
def y(d): return f"{d['false_frames']}/{d['spill_major']}/{d['spill_minor']}/{d['osh_frames']}+{d['refl_frames']}/{d['seg_found']} of {d['seg']} visits {d['visits_found']}/{d['visits']}"
r = ['yard y61']
for v in ['NEW'] + V:
    d = ld(f'{D}/res/sets/score61_yard61_{v}.json'); r.append(y(d) if d else '-')
    if d: add(v, d, True)
rows.append('| ' + ' | '.join(r) + ' |')
rows += ['', 'Pooled (twin unseen s282+s283 + sim 5 domains + yard y61): false / major spill / minor spill / own shadow (osh) / segments found:']
for k, p in pool.items(): rows.append(f"- {k}: {p['false']} / {p['spill_major']} / {p['spill_minor']} / {p['osh']} / {p['seg_found']} of {p['seg']}")
txt = 'Cells: false / major spill / minor spill / own shadow osh + refl59 reflection frames / segments found of N (all re-scored with dsc61d / score61d)\n\n' + '\n'.join(rows) + '\n'
open(f'{D}/res/t61d_main_table.md', 'w').write(txt); print(txt)
