"""t45d/insp2.py SFX KIND [bad|ok] TAGS..: compact per-case lines (dev)"""
import sys, json
sfx, kind, mode = sys.argv[1:4]
for tag in sys.argv[4:]:
    for l in open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/t45d/out/{tag}.g45d{sfx}.jsonl'):
        r = json.loads(l)
        if r['kind'] != kind or 'st' not in r: continue
        comb = 'ok' if (r['dec']['G5'] == 'ok' or r['tile']['G5'] == 'ok') else r['dec']['G5']
        good = comb == 'ok' if kind == 'synT' else comb != 'ok'
        if (mode == 'bad') == good: continue
        ov = [x.get('ov') for x in r['rows'] if x['st'] and x.get('ov') is not None]
        segs = ' | '.join(f"J{s['J']} G{s.get('G')} z{s.get('z')} m{s.get('mon')} r{s.get('res')} sc{s.get('sc')} {s.get('why', '')}" for s in r['st']['G5'])
        print(tag[-4:], r['ci'], r['zkind'], 'R' if r['real']['still'] else '-', comb, r['dec']['G5'], r['tile']['G5'], 'hold', r['hw']['G5']['hold_t'], 'ov', [round(min(ov), 2), round(ov[-1], 2)] if ov else None, '::', segs)
