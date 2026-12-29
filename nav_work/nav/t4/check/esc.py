import json,sys
for grp in sys.argv[1:]:
    fs=grp.split(','); wk=0; esc=0; side=0; home_esc=0; home=0
    for f in fs:
        for l in open(f):
            r=json.loads(l); fo=r.get('follow') or {}
            m=str(r.get('mode'))
            if fo.get('kind')=='follow' and fo.get('act')=='Walk':
                wk+=1; esc+= m.startswith(('Escape','TurnAway'))
                side+= abs((fo.get('head') or {}).get('j',0))>0.8
            if fo.get('kind')=='home':
                home+=1; home_esc+=m.startswith(('Escape','TurnAway'))
    print('%s x%d: follow-Walk frames %d, escape/turnaway %.1f%%, head |j|>0.8 while walking %.1f%%; home frames %d escape %.1f%%'%(fs[0].split('/')[-1][:4],len(fs),wk,100*esc/max(wk,1),100*side/max(wk,1),home,100*home_esc/max(home,1)))
