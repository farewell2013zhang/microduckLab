import json,sys,math
H=math.radians(13.1)
for grp in sys.argv[1:]:
    fs=grp.split(','); d={}
    for f in fs:
        for l in open(f):
            r=json.loads(l); fo=r.get('follow') or {}
            if fo.get('kind')!='follow': continue
            a=str(fo.get('act'))[:4]; x=d.setdefault(a,[0,0,0]); x[0]+=1; x[1]+=fo['in_view']; x[2]+= (0<=fo.get('unseen',-1)<1)
    tot=sum(v[0] for v in d.values())
    print(fs[0].split('/')[-1][:4], ' '.join('%s: %.0f%% of time, in view %.1f%%, seen<1s %.1f%%;'%(k,100*v[0]/tot,100*v[1]/v[0],100*v[2]/v[0]) for k,v in sorted(d.items())))
