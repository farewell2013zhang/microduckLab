"""t61c/mktab.py: res/t61c_main_table.md: per set false / major spill / minor spill / segments found / refl for NEW, T61b C12_S3+pf and T61c variants"""
import json, os
N = '/Users/samsung-pc/MicroduckLab/nav_work/nav'; D = f'{N}/t61c'; B = f'{N}/t61b/res/sets'
V = ['C12_S3_m0', 'C12_S3_m1', 'C12_S4_m0', 'C12_S4_m1', 'C12_S3+S4_m0', 'C12_S3+S4_m1']
SETS = [('twin s282+s283 (unseen)', 'fresh59_cd'), ('twin s280+s281 (dev)', 'fresh59_ab'), ('sim seq', 'sim_seq'), ('sim held', 'sim_held'),
        ('sim real (nodev)', 'sim_realnodev'), ('sim photo_old', 'sim_photo_old'), ('sim photo_gen', 'sim_photo_gen')]
def c(d): return f"{d['false']}/{d['spill_major']}/{d['spill_minor']}/{d['seg_found']} of {d['seg']}/r{d['refl']}"
def ld(p):
    try: return json.load(open(p))
    except Exception: return None
rows = ['| set | NEW | T61b C12_S3+pf | ' + ' | '.join(V) + ' |', '|' + '---|' * (3 + len(V))]
pool = {}
for nm, k in SETS:
    d0 = ld(f'{D}/res/sets/dsc_{k}_{V[0]}.json')
    bk = {'fresh59_ab': None}.get(k, k)
    db = ld(f'{B}/dsc_{k}_C12_S3_pf.json') if bk else None
    if k == 'fresh59_ab':
        a, b2 = ld(f'{B}/dsc_fresh59_a_C12_S3_pf.json'), ld(f'{B}/dsc_fresh59_b_C12_S3_pf.json')
        db = dict(newc={q: a['newc'][q] + b2['newc'][q] for q in ('false', 'spill_major', 'spill_minor', 'seg_found', 'seg', 'refl')})
    r = [nm, c(d0['refc']), c(db['newc']) if db else '-']
    for v in V:
        d = ld(f'{D}/res/sets/dsc_{k}_{v}.json'); r.append(c(d['newc']) if d else '-')
        if d and k not in ('fresh59_ab',):
            for q in ('false', 'spill_major', 'seg_found', 'seg'): pool.setdefault(v, {}).setdefault(q, 0); pool[v][q] += d['newc'][q]
    if k != 'fresh59_ab':
        for q in ('false', 'spill_major', 'seg_found', 'seg'):
            pool.setdefault('NEW', {}).setdefault(q, 0); pool['NEW'][q] += d0['refc'][q]
            if db: pool.setdefault('T61b', {}).setdefault(q, 0); pool['T61b'][q] += db['newc'][q]
    rows.append('| ' + ' | '.join(r) + ' |')
def y(p):
    d = ld(p); return (f"{d['false_frames']}/{d['spill_major']}/{d['spill_minor']}/{d['seg_found']} of {d['seg']}/r{d['refl_frames']} visits {d['visits_found']}/{d['visits']}", d) if d else ('-', None)
r = ['yard y61', y(f'{N}/t61/res/sets/score61_yard61_NEW.json')[0], y(f'{B}/score61_yard61_C12_S3_pf.json')[0]]
for nm, p in (('NEW', f'{N}/t61/res/sets/score61_yard61_NEW.json'), ('T61b', f'{B}/score61_yard61_C12_S3_pf.json')):
    d = ld(p); pool[nm]['false'] += d['false_frames']; pool[nm]['spill_major'] += d['spill_major']; pool[nm]['seg_found'] += d['seg_found']; pool[nm]['seg'] += d['seg']
for v in V:
    s, d = y(f'{D}/res/sets/score61_yard61_{v}.json'); r.append(s)
    if d: pool[v]['false'] += d['false_frames']; pool[v]['spill_major'] += d['spill_major']; pool[v]['seg_found'] += d['seg_found']; pool[v]['seg'] += d['seg']
rows.append('| ' + ' | '.join(r) + ' |')
rows.append(''); rows.append('Pooled (twin unseen s282+s283 + sim 5 domains + yard y61), false / major spill / segments found:')
for k, v in pool.items(): rows.append(f"- {k}: {v['false']} / {v['spill_major']} / {v['seg_found']} of {v['seg']}")
open(f'{D}/res/t61c_main_table.md', 'w').write('Cells: false / major spill / minor spill / segments found of N / refl frames\n\n' + '\n'.join(rows) + '\n')
print('\n'.join(rows))
