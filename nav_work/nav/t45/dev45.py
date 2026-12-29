import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l); print(r['ci'], r.get('kind'), r.get('lab'), r.get('res'), r.get('dec'), r.get('why'), r.get('ms'), [(x['v'], x['why'], x['lmax'], x.get('ov')) for x in r.get('rows', [])][-6:])
    if 'full' in r: print('   full', r['full']['res'], r['full']['ms'], len(r['full']['regs']))
