"""t61b/tables61b.py: collect res/sets/*.json (dsc61b) + yard score jsons into res/t61c_tables.txt"""
import json, glob, os
D = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61c'; T61 = '/Users/samsung-pc/MicroduckLab/nav_work/nav/t61'
K = ('false', 'false2', 'spill_major', 'spill_minor', 'spill2', 'refl', 'miss', 'hit', 'mov', 'seg_found', 'seg', 'iou')
rows = ['| set/det | ' + ' | '.join(K) + ' |']
for fn in sorted(glob.glob(f'{D}/res/sets/dsc_*.json')):
    try: d = json.load(open(fn))
    except Exception: continue
    nm = os.path.basename(fn)[4:-5]
    if nm.endswith('__REF'): rows.append(f'| {nm[:-5]} NEW | ' + ' | '.join(str(d['refc'][k]) for k in K) + ' |')
    rows.append(f'| {nm} | ' + ' | '.join(str(d['newc'][k]) for k in K) + f" | s4g={d['newc'].get('s4g')}")
for fn in sorted(glob.glob(f'{D}/res/sets/score61_*.json')) + sorted(glob.glob(f'{T61}/res/sets/score61_yard61_*.json')):
    d = json.load(open(fn)); rows.append(f'| {os.path.basename(fn)} | ' + json.dumps({k: d[k] for k in d if not isinstance(d[k], (list, dict))})[:600])
open(f'{D}/res/t61c_tables.txt', 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))
