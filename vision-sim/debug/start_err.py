import json
for n,s in (('crossing',2),('two_objects',1),('rolling',2)):
    r=[json.loads(l) for l in open(f'runs_mgc/{n}_15hz_s{s}_v2.jsonl')]
    st=[b for a,b in zip(r,r[1:]) if a['state']=='acquire' and b['state']=='track']
    print(n,s,[(q['t'],round(q['bearing_err_deg'],1),q['ghost_err_deg']) for q in st], 'wrong on mirror', sum(1 for q in r if q['bearing_err_deg'] and q['bearing_err_deg']>5 and q['ghost_err_deg'].get('mirror',99)<3))
