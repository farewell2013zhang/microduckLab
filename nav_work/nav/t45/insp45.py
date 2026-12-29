import sys, json
sfx, W, kinds, decs = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4].split(',')
for t in sys.argv[5:]:
    cs = json.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/diag45/out/{t}.cases45.json'))['cases']
    for l in open(f'out/{t}.grow45{sfx}.jsonl'):
        r = json.loads(l); c = cs[r['ci']]
        k = c['kind'] if c['kind'] != 'fix' else 'fix' + c['lab'] + ('u' if c.get('res') in ('unk', 'timeout') else '')
        if k not in kinds or r['dec'][W] not in decs: continue
        st = dict(r.get('st', {}).get(W, {})); st.pop('X', None)
        rows = r.get('rows', [])
        ov = [x.get('ov') for x in rows]
        print(t[-4:], r['ci'], k, r['dec'], 'nst', r.get('nst'), r.get('why'), st, 'area', [x['area'] for x in rows][::4], 'ov', ov[::4], 'why', [x['why'] for x in rows if x['st']][:6])
