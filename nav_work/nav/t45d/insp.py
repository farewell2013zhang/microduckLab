"""t45d/insp.py SFX TAG KIND [VERD]: per case look / tile / seg stats (dev)"""
import sys, json
sfx, tag, kind = sys.argv[1:4]; vf = sys.argv[4] if len(sys.argv) > 4 else None
for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t45d/out/{tag}.g45d{sfx}.jsonl'):
    r = json.loads(l)
    if r['kind'] != kind or 'st' not in r: continue
    if vf and r['dec']['G5'] != vf and r['tile']['G5'] != vf: continue
    print(r['ci'], r['zkind'], 'real', r['real']['still'], 'look', r['dec']['G5'], 'tile', r['tile']['G5'], r['hw']['G5'])
    for s in r['st']['G5']: print('   ', {k: v for k, v in s.items() if k not in ('X', 'tt')}, 'X', s.get('X', [])[-3:])
