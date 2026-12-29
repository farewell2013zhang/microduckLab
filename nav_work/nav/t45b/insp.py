import json,sys
tag=sys.argv[1]; sfx=sys.argv[2] if len(sys.argv)>2 else ''; cls=sys.argv[3] if len(sys.argv)>3 else 'synS'; W='G10'
cs=json.load(open(f'/Users/samsung-pc/MicroduckLab/nav_work/nav/diag45/out/{tag}.cases45.json'))['cases']
for l in open(f'out/{tag}.g45b{sfx}.jsonl'):
    r=json.loads(l)
    if r['kind']!=cls: continue
    st=r.get('st',{}).get(W,{})
    if cls=='synS' and r['dec'][W]!='ok': continue
    print(r['ci'],r.get('zkind'),r['dec'][W],r['tile'][W],{k:st.get(k) for k in ('J','At','Az','zt','zz','ep','thr','sig','rho','lo','hi','band','ch','why','vx','vy','vz')}, 'ov',[x.get('ov') for x in r.get('rows',[])][-1:], 'area',[x['area'] for x in r.get('rows',[])][:1])
